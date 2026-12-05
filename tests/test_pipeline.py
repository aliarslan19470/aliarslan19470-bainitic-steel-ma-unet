"""Checks the data steps (no PyTorch needed) on a small FAKE dataset in the expected format.

Run: python tests/test_pipeline.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402

TMP = Path(__file__).resolve().parent / "_tmp"

import make_masks  # noqa: E402
import split_data  # noqa: E402
from imageio_utils import read_gray_uint8, to_model_input  # noqa: E402
from inference import tile_starts  # noqa: E402
from metrics import iou_dice  # noqa: E402
from patches import PatchSampler  # noqa: E402


def use_fake_config():
    """Point config at the fake dataset. Done inside main(), so importing this file changes nothing."""
    C.RAW_DIR, C.IMAGE_DIR = TMP / "raw", TMP / "raw" / "images"
    C.MASK_DIR, C.SPLIT_FILE = TMP / "masks", TMP / "splits.csv"
    C.POLYGON_CSV, C.METADATA_CSV = TMP / "raw" / "polygons.csv", TMP / "raw" / "metadata.csv"
    C.COL_AGREEMENT = "n_experts"
    C.COL_IMAGE, C.COL_SPECIMEN, C.CSV_SEP, C.POI_CSV = "image_name", "sample_id", ",", None


def make_fake():
    use_fake_config()
    shutil.rmtree(TMP, ignore_errors=True)
    C.IMAGE_DIR.mkdir(parents=True)
    polys, meta = [], []
    for i in range(10):
        name = f"img_{i:02d}"
        Image.fromarray(np.full((300, 400), 120, np.uint8)).save(C.IMAGE_DIR / f"{name}.png")
        polys.append({"image_name": name, "polygon": "POLYGON ((10 10, 60 10, 60 50, 10 50, 10 10))", "n_experts": 3})
        polys.append({"image_name": name, "polygon": "[(100, 100), (150, 100), (150, 160)]", "n_experts": 1})
        meta.append({"image_name": f"{name}.png", "sample_id": f"S{i // 2}"})
    pd.DataFrame(polys).to_csv(C.POLYGON_CSV, index=False)
    pd.DataFrame(meta).to_csv(C.METADATA_CSV, index=False)


def main():
    make_fake()
    make_masks.build_masks()
    m = np.array(Image.open(C.MASK_DIR / "img_00.png"))
    assert m[30, 30] == 255, "full-agreement polygon should be 255"
    assert m[120, 140] == 85, "single-expert polygon should be a soft label of 85 (1/3)"

    split_data.make_split()
    s = pd.read_csv(C.SPLIT_FILE)
    leaks = s.groupby("sample_id").split.nunique().max()
    assert leaks == 1, "a specimen appears in more than one split"
    assert set(s.split) == {"train", "val", "test"}

    # --- polygon parsing edge cases ---
    sci = make_masks.parse_polygons("POLYGON ((1e1 1E1, 6.0e1 10, 60 5e1, 10 50))")
    assert np.allclose(sci[0][0], (10, 10)), "scientific notation must parse"
    multi = make_masks.parse_polygons(
        "MULTIPOLYGON (((0 0, 5 0, 5 5, 0 0)), ((10 10, 20 10, 20 20, 10 10)))")
    assert len(multi) == 2, "MULTIPOLYGON should give two rings"
    for bad in ["", "POLYGON ((1 1, 2 2))"]:
        try:
            make_masks.parse_polygons(bad)
            raise AssertionError(f"bad polygon {bad!r} should raise")
        except ValueError:
            pass

    # --- patch sampler: small images, MA-centred sampling, different seeds ---
    small_img = np.full((100, 150), 50, np.uint8)
    small_mask = np.zeros((100, 150), np.uint8); small_mask[40:60, 40:60] = 255
    sp = PatchSampler([(small_img, small_mask)], patch=256, pos_fraction=1.0)
    a_, b_ = sp.sample(0, np.random.default_rng(1))
    assert a_.shape == (256, 256) and b_.dtype == np.uint8, "small image must be padded to the patch"
    big_mask = np.zeros((1000, 1000), np.uint8); big_mask[900:910, 900:910] = 255
    sp = PatchSampler([(np.zeros((1000, 1000), np.uint8), big_mask)], patch=256, pos_fraction=1.0)
    hits = sum((sp.sample(0, np.random.default_rng(k))[1] > 127).any() for k in range(20))
    assert hits == 20, "pos_fraction=1 patches must always contain MA"
    ramp = (np.arange(1000 * 1000) % 251).reshape(1000, 1000).astype(np.uint8)
    sp = PatchSampler([(ramp, np.zeros_like(ramp))], patch=256, pos_fraction=0.0)
    p1 = sp.sample(0, np.random.default_rng(1), augment=False)[0]
    p2 = sp.sample(0, np.random.default_rng(2), augment=False)[0]
    assert not np.array_equal(p1, p2), "different seeds should give different crops"

    # --- tiling covers the whole image ---
    for length in (300, 512, 513, 1024, 1500):
        st = tile_starts(max(length, 512), 512, 448)
        assert st[0] == 0 and st[-1] + 512 == max(length, 512)
        assert all(b - a <= 448 for a, b in zip(st, st[1:]))

    # --- 16-bit images are rescaled, not clipped ---
    p16 = TMP / "img16.png"
    Image.fromarray(np.array([[0, 30000], [60000, 65535]], np.uint16)).save(p16)
    g = read_gray_uint8(p16)
    assert g.dtype == np.uint8 and g.min() == 0 and g.max() == 255
    x = to_model_input(g)
    assert x.shape == (3, 2, 2) and x.dtype == np.float32

    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:5, :5] = True
    iou, dice = iou_dice(a, b)
    assert abs(iou - 0.5) < 1e-9 and abs(dice - 2 / 3) < 1e-9
    shutil.rmtree(TMP)
    print("\nALL DATA-PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
