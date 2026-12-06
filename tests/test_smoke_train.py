"""End-to-end smoke test: masks -> split -> train -> resume -> evaluate on a tiny FAKE dataset, CPU only.

The fake files use EXACTLY the Aachen-Heerlen format (';'-separated polygon and point-of-interest CSVs,
metadata with a 'type' column), so the real settings in config.py are tested; only paths and training
size are changed. The numbers it produces mean nothing (random images, 1-2 epochs).
Skipped if torch or segmentation-models-pytorch is not installed.
Run: pytest -v tests/test_smoke_train.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402

POLY, POI, META = ("nature_scidata_heerlen_aachen_steel_annotations_polygon.csv",
                   "nature_scidata_heerlen_aachen_steel_annotations_POI.csv", "nature_scidata_steel_metadata.csv")
TYPES = ["01", "1", "2", "3", "5", "8", "10", "11", "12", "CFB2"]  # '01' and '1' are different steels


def fake_dataset(raw, rng):
    """10 steel types x 3 images; bright disks = 'MA islands'. The 3rd image of each steel was
    annotated but has no agreed island (empty mask); one extra image was never annotated."""
    (raw / "images" / "PNG").mkdir(parents=True)
    polys, pois, meta = [], [], []
    yy, xx = np.mgrid[:120, :160]
    for k, steel in enumerate(TYPES):
        for j in range(3):
            name = f"IMG_{k * 3 + j:05d}.png"
            img = rng.integers(60, 100, (120, 160)).astype(np.uint8)
            agreed = []
            if j < 2:
                cx, cy = int(rng.integers(30, 130)), int(rng.integers(30, 90))
                img[(xx - cx) ** 2 + (yy - cy) ** 2 < 15 ** 2] = 220
                ring = [(int(cx + 15 * np.cos(a)), int(cy + 15 * np.sin(a))) for a in np.linspace(0, 2 * np.pi, 24)]
                polys.append({"image_url": name, "point": str((cx, cy)), "polygon": str(ring)})
                agreed = [(cx, cy)]
            pois.append({"image_url": name, "A": str(agreed), "B": str(agreed), "C": "[]",
                         "doubleAgreement": str(agreed), "tripleAgreement": str(agreed if j == 0 else [])})
            Image.fromarray(img).convert("P").save(raw / "images" / "PNG" / name)  # palette PNG like the dataset
            meta.append({"image_url": name, "type": steel, "temperature": 400 if k % 2 else 500})
    Image.fromarray(np.zeros((120, 160), np.uint8)).save(raw / "images" / "PNG" / "IMG_99999.png")
    meta.append({"image_url": "IMG_99999.png", "type": "1", "temperature": 400})
    pd.DataFrame(polys).to_csv(raw / POLY, sep=";", index=False)
    pd.DataFrame(pois).to_csv(raw / POI, sep=";", index=False)
    pd.DataFrame(meta).to_csv(raw / META, index=False)


def test_full_pipeline_runs(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    fake_dataset(raw, np.random.default_rng(0))
    for k, v in {"RAW_DIR": raw, "IMAGE_DIR": raw / "images", "MASK_DIR": tmp_path / "masks",
                 "SPLIT_FILE": tmp_path / "splits.csv", "POLYGON_CSV": raw / POLY,
                 "POI_CSV": raw / POI, "METADATA_CSV": raw / META,
                 "RESULTS_DIR": tmp_path / "results",
                 # the dataset settings, as in config.py (set again in case another test changed them)
                 "CSV_SEP": ";", "COL_IMAGE": "image_url", "COL_POLYGON": "polygon", "COL_POINT": "point",
                 "COL_AGREEMENT": None, "COL_EXPERT": None, "COL_SPECIMEN": "type", "COL_TEMPERATURE": None,
                 "POLY_COORD_SIZE": None, "INCLUDE_IMAGES_WITHOUT_POLYGONS": True,
                 "ENCODER_WEIGHTS": None, "PATCH": 64, "EPOCHS": 2, "BATCH_SIZE": 4,
                 "PATCHES_PER_IMAGE": 2, "NUM_WORKERS": 0}.items():
        monkeypatch.setattr(C, k, v)
    import evaluate
    import make_masks
    import split_data
    import train

    stats = make_masks.build_masks()
    assert stats["done"] == 20 and stats["empty"] == 10 and stats["skipped"] == 0 and not stats["scale_warning"]
    assert not (C.MASK_DIR / "img_99999.png").exists(), "never-annotated image must not become an empty mask"
    split_data.make_split()
    split = pd.read_csv(C.SPLIT_FILE, dtype={"type": str})
    assert split.type.nunique() == 10 and split.groupby("type").split.nunique().max() == 1

    train.main()  # 2 epochs
    res = C.RESULTS_DIR
    assert (res / "best_unet.pt").exists() and (res / "last.pt").exists()
    assert (res / "splits.csv").exists(), "a copy of the split goes with the results"

    # simulate a Colab disconnect after epoch 1: the run must continue at epoch 2, not start again
    import torch
    ck = torch.load(res / "last.pt", weights_only=False)
    ck["epoch"], ck["log"] = 1, ck["log"][:1]
    ck["sched"]["last_epoch"] = ck["sched"]["_step_count"] = 1
    torch.save(ck, res / "last.pt")
    train.main()
    log = pd.read_csv(res / "training_log.csv")
    assert list(log.epoch) == [1, 2]

    # resuming with a different number of epochs would use the wrong learning-rate schedule: refuse
    monkeypatch.setattr(C, "EPOCHS", 3)
    with pytest.raises(SystemExit, match="2-epoch run"):
        train.main()
    monkeypatch.setattr(C, "EPOCHS", 2)

    evaluate.main()
    per_image = pd.read_csv(res / "test_per_image.csv")
    assert set(per_image.stem) == set(split.loc[split.split == "test", "stem"])
    assert not set(per_image.stem) & set(split.loc[split.split != "test", "stem"])
    summary = json.loads((res / "test_summary.json").read_text())
    assert summary["test_specimens"] == 2 and summary["test_images"] == 6
    spec = pd.read_csv(res / "test_per_specimen.csv")
    assert {"iou_ma_pooled", "iou_background_pooled", "ma_fraction_abs_error"} <= set(spec.columns)
    assert len(list((res / "overlays").glob("*.png"))) == 4  # 2 per test specimen
    by_temp = pd.read_csv(res / "test_per_temperature.csv", dtype={"specimen": str})
    assert set(by_temp.specimen) == {"all"} | set(spec.specimen.astype(str))

    import morphology
    morphology.main()
    summary = pd.read_csv(res / "morphology_summary.csv", dtype={"steel": str})
    assert set(summary.source) == {"labelled", "predicted"} and (res / "morphology.png").exists()
    labelled = summary[summary.source == "labelled"]
    assert (labelled.islands_per_image > 0).all() and labelled.median_aspect_ratio.between(1, 2).all()
