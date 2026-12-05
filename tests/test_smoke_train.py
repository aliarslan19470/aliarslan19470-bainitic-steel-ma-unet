"""End-to-end smoke test: masks -> split -> train -> resume -> evaluate on a tiny FAKE dataset, CPU only.

It checks that the whole pipeline runs and writes its result files. The numbers it produces mean nothing
(random fake images, 1-2 epochs). Skipped if torch or segmentation-models-pytorch is not installed.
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


def fake_dataset(raw, rng):
    """10 specimens (5 at 400 C, 5 at 500 C), 3 images each; bright disks = 'MA islands'."""
    (raw / "images").mkdir(parents=True)
    polys, meta = [], []
    yy, xx = np.mgrid[:120, :160]
    for k in range(10):
        for j in range(3):
            name = f"S{k}_img{j}"
            img = rng.integers(60, 100, (120, 160)).astype(np.uint8)
            if j < 2:  # the third image of every specimen has no MA at all
                cx, cy = rng.integers(30, 130), rng.integers(30, 90)
                img[(xx - cx) ** 2 + (yy - cy) ** 2 < 15 ** 2] = 220
                ring = ", ".join(f"{cx + 15 * np.cos(a):.1f} {cy + 15 * np.sin(a):.1f}"
                                 for a in np.linspace(0, 2 * np.pi, 24))
                polys.append({"image_name": name, "polygon": f"POLYGON (({ring}))", "n_experts": 3})
            Image.fromarray(img).save(raw / "images" / f"{name}.png")
            meta.append({"image_name": f"{name}.png", "sample_id": f"S{k}", "temperature": 400 if k < 5 else 500})
    pd.DataFrame(polys).to_csv(raw / "polygons.csv", index=False)
    pd.DataFrame(meta).to_csv(raw / "metadata.csv", index=False)


def test_full_pipeline_runs(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    fake_dataset(raw, np.random.default_rng(0))
    for k, v in {"RAW_DIR": raw, "IMAGE_DIR": raw / "images", "MASK_DIR": tmp_path / "masks",
                 "SPLIT_FILE": tmp_path / "splits.csv", "POLYGON_CSV": raw / "polygons.csv",
                 "METADATA_CSV": raw / "metadata.csv", "RESULTS_DIR": tmp_path / "results",
                 "COL_AGREEMENT": "n_experts", "COL_EXPERT": None, "COL_TEMPERATURE": "temperature",
                 "ENCODER_WEIGHTS": None, "PATCH": 64, "EPOCHS": 1, "BATCH_SIZE": 4,
                 "PATCHES_PER_IMAGE": 2, "NUM_WORKERS": 0}.items():
        monkeypatch.setattr(C, k, v)
    import evaluate
    import make_masks
    import split_data
    import train

    stats = make_masks.build_masks()
    assert stats["done"] == 20 and stats["empty"] == 10 and not stats["scale_warning"]
    split_data.make_split()
    split = pd.read_csv(C.SPLIT_FILE)
    assert split.groupby("sample_id").split.nunique().max() == 1

    train.main()  # epoch 1
    res = C.RESULTS_DIR
    assert (res / "best_unet.pt").exists() and (res / "last.pt").exists()
    monkeypatch.setattr(C, "EPOCHS", 2)
    train.main()  # must resume at epoch 2, not start again
    log = pd.read_csv(res / "training_log.csv")
    assert list(log.epoch) == [1, 2]

    evaluate.main()
    per_image = pd.read_csv(res / "test_per_image.csv")
    assert set(per_image.stem) == set(split.loc[split.split == "test", "stem"])
    assert not set(per_image.stem) & set(split.loc[split.split != "test", "stem"])
    summary = json.loads((res / "test_summary.json").read_text())
    assert summary["test_specimens"] == 2 and summary["test_images"] == 6
    spec = pd.read_csv(res / "test_per_specimen.csv")
    assert {"iou_ma_pooled", "iou_background_pooled", "ma_fraction_abs_error"} <= set(spec.columns)
    assert len(list((res / "overlays").glob("*.png"))) == 4  # 2 per test specimen
