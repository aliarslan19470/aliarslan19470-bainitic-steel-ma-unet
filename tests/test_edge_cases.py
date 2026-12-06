"""Edge-case tests for the data pipeline, metrics and claims (pytest). No GPU, no real data.

Every test describes the CORRECT behaviour; all must pass.
Run: pytest -v tests/
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import config as C  # noqa: E402
import imageio_utils  # noqa: E402
import make_masks  # noqa: E402
import split_data  # noqa: E402
from inference import tile_starts  # noqa: E402
from metrics import area_fraction, iou_dice, majority, summarize  # noqa: E402
from patches import PatchSampler, pad_to  # noqa: E402

ROOT = SRC.parent


# --------------------------------------------------------------------------- helpers
@pytest.fixture
def env(tmp_path, monkeypatch):
    """Point config at an empty fake dataset in a temporary folder."""
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    for k, v in {"RAW_DIR": raw, "IMAGE_DIR": raw / "images", "MASK_DIR": tmp_path / "masks",
                 "SPLIT_FILE": tmp_path / "splits.csv", "POLYGON_CSV": raw / "polygons.csv",
                 "METADATA_CSV": raw / "metadata.csv", "RESULTS_DIR": tmp_path / "results",
                 "COL_IMAGE": "image_name", "COL_POLYGON": "polygon", "COL_AGREEMENT": "n_experts",
                 "COL_EXPERT": None, "N_EXPERTS": 3, "POLY_COORD_SIZE": None, "COL_SPECIMEN": "sample_id",
                 "COL_TEMPERATURE": None, "INCLUDE_IMAGES_WITHOUT_POLYGONS": True,
                 "CSV_SEP": ",", "POI_CSV": None, "COL_POINT": "point"}.items():
        monkeypatch.setattr(C, k, v)
    return tmp_path


def save_img(name, h, w, value=120, sub=""):
    d = C.IMAGE_DIR / sub
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((h, w), value, np.uint8)).save(d / name)


def square(x0, y0, x1, y1):
    return f"POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"


def write_polys(rows):
    pd.DataFrame(rows).to_csv(C.POLYGON_CSV, index=False)


def read_mask(stem):
    return np.array(Image.open(C.MASK_DIR / f"{stem}.png"))


def write_masks_and_meta(meta_rows):
    C.MASK_DIR.mkdir(parents=True, exist_ok=True)
    for r in meta_rows:
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(C.MASK_DIR / f"{imageio_utils.stem_key(r['image_name'])}.png")
    pd.DataFrame(meta_rows).to_csv(C.METADATA_CSV, index=False)


# =========================================================================== polygon parsing
def test_wkt_variants_parse():
    multi = make_masks.parse_polygons(
        "MULTIPOLYGON (((0 0, 9 0, 9 9, 0 0), (2 2, 3 2, 3 3, 2 2)), ((10 10, 20 10, 20 20, 10 10)))")
    assert len(multi) == 2 and np.allclose(multi[0][1], (9, 0)) and np.allclose(multi[1][0], (10, 10))
    hole = make_masks.parse_polygons("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 3 2, 3 3, 2 2))")
    assert len(hole) == 1 and len(hole[0]) == 5, "holes are dropped, outer ring kept"
    z = make_masks.parse_polygons("POLYGON Z ((0 0 5, 10 0 5, 10 10 5, 0 0 5))")
    assert z[0].shape == (4, 2)
    sci = make_masks.parse_polygons("POLYGON ((1e1 1E1, 6.0e1 10, 60 5e+1, 1e1 1e1))")
    assert np.allclose(sci[0][2], (60, 50))
    assert make_masks.parse_polygons("[(1, 2), (3, 4), (5, 7)]")[0].shape == (3, 2)


def test_leading_decimal_and_plus_sign_coordinates():
    r = make_masks.parse_polygons("POLYGON ((.5 0, +10 0, 10 -.25, .5 0))")
    assert np.allclose(r[0][:3], [(0.5, 0), (10, 0), (10, -0.25)])


def test_bad_polygons_are_skipped_and_counted(env):
    save_img("a.png", 50, 50)
    write_polys([{"image_name": "a", "polygon": square(5, 5, 20, 20), "n_experts": 3}]
                + [{"image_name": "a", "polygon": bad, "n_experts": 3}
                   for bad in ["", float("nan"), "POLYGON EMPTY", "POLYGON ((1 1, 2 2))", "garbage"]])
    stats = make_masks.build_masks()
    assert stats["skipped"] == 5 and stats["done"] == 1
    assert read_mask("a")[10, 10] == 255


def test_self_intersecting_polygon_does_not_crash(env):
    save_img("bow.png", 50, 50)
    write_polys([{"image_name": "bow", "polygon": "POLYGON ((0 0, 40 40, 40 0, 0 40, 0 0))", "n_experts": 3}])
    make_masks.build_masks()
    m = read_mask("bow")
    assert m[20, 5] == 255 and m[20, 35] == 255  # both lobes of the bow-tie are filled


def test_coordinates_outside_image_are_counted(env):
    save_img("o.png", 50, 50)
    write_polys([{"image_name": "o", "polygon": square(30, 30, 90, 90), "n_experts": 3}])
    assert make_masks.build_masks()["outside"] == 1


# =========================================================================== coordinate scaling
def test_poly_coord_size_rescales(env, monkeypatch):
    monkeypatch.setattr(C, "POLY_COORD_SIZE", (1024, 768))
    save_img("big.png", 1536, 2048)
    write_polys([{"image_name": "big", "polygon": square(500, 300, 1000, 700), "n_experts": 3}])
    stats = make_masks.build_masks()
    m = read_mask("big")
    assert m[700, 1100] == 255 and m[350, 550] == 0  # drawn at 2x
    assert not stats["scale_warning"]


def test_downscaled_coordinates_are_detected(env):
    """Polygons drawn in 1024x768 space on 2048x1536 files with POLY_COORD_SIZE=None land in one corner."""
    save_img("big.png", 1536, 2048)
    write_polys([{"image_name": "big", "polygon": square(10, 10, 1000, 750), "n_experts": 3}])
    assert make_masks.build_masks()["scale_warning"]


# =========================================================================== soft labels
def test_agreement_count_gives_soft_labels_and_overlap_takes_max(env):
    save_img("s.png", 60, 60)
    write_polys([{"image_name": "s", "polygon": square(0, 0, 40, 40), "n_experts": 1},
                 {"image_name": "s", "polygon": square(20, 20, 59, 59), "n_experts": 2}])
    make_masks.build_masks()
    m = read_mask("s")
    assert m[10, 10] == 85 and m[30, 30] == 170 and m[50, 50] == 170


@pytest.mark.parametrize("bad", [4, 0, float("nan"), "three"])
def test_impossible_agreement_is_skipped(env, bad):
    save_img("w.png", 50, 50)
    write_polys([{"image_name": "w", "polygon": square(5, 5, 30, 30), "n_experts": bad}])
    stats = make_masks.build_masks()
    assert stats["skipped"] == 1 and read_mask("w").max() == 0


def test_per_expert_rows_are_averaged(env, monkeypatch):
    """One row per expert polygon: the mask must be the FRACTION of experts, not the union."""
    monkeypatch.setattr(C, "COL_AGREEMENT", None)
    monkeypatch.setattr(C, "COL_EXPERT", "expert")
    save_img("u.png", 60, 60)
    write_polys([{"image_name": "u", "expert": e, "polygon": square(0, 0, 20, 20)} for e in ("A", "B", "C")]
                + [{"image_name": "u", "expert": e, "polygon": square(30, 30, 50, 50)} for e in ("A", "B")]
                + [{"image_name": "u", "expert": "A", "polygon": square(52, 52, 58, 58)},
                   {"image_name": "u", "expert": "A", "polygon": square(0, 0, 10, 10)}])  # A overlaps itself
    make_masks.build_masks()
    m = read_mask("u")
    assert m[15, 15] == 255 and m[5, 5] == 255, "an expert's overlapping polygons count once"
    assert m[40, 40] == 170 and majority(m)[40, 40]
    assert m[55, 55] == 85 and not majority(m)[55, 55]


def test_aachen_heerlen_format_poi_agreement(env, monkeypatch):
    """The real dataset: ';'-separated CSVs, each polygon tied to a point that 2 or 3 experts marked."""
    poi_csv = C.RAW_DIR / "poi.csv"
    monkeypatch.setattr(C, "COL_AGREEMENT", None)
    monkeypatch.setattr(C, "CSV_SEP", ";")
    monkeypatch.setattr(C, "POI_CSV", poi_csv)
    for name in ("a", "empty", "never_annotated"):
        save_img(f"{name}.png", 60, 60)
    pd.DataFrame([
        {"image_name": "a.png", "point": "(5, 5)", "polygon": "[(0, 0), (20, 0), (20, 20), (0, 20)]"},
        {"image_name": "a.png", "point": "(40, 40)", "polygon": "[(30, 30), (50, 30), (50, 50), (30, 50)]"},
        {"image_name": "a.png", "point": "(55, 5)", "polygon": "[(52, 0), (59, 0), (59, 9)]"},  # point not in POI
    ]).to_csv(C.POLYGON_CSV, sep=";", index=False)
    pd.DataFrame([
        {"image_name": "a.png", "A": "[(5, 5), (40, 40)]", "B": "[(5, 5)]", "C": "[(40, 40)]",
         "doubleAgreement": "[(5, 5), (40, 40)]", "tripleAgreement": "[(5, 5)]"},
        {"image_name": "empty.png", "A": "[]", "B": "[]", "C": "[]", "doubleAgreement": "[]",
         "tripleAgreement": float("nan")},
    ]).to_csv(poi_csv, sep=";", index=False)
    stats = make_masks.build_masks()
    m = read_mask("a")
    assert m[10, 10] == 255 and m[40, 40] == 170, "3/3 experts -> 255, 2/3 -> 170"
    assert stats["skipped"] == 1 and m[3, 56] == 0, "a polygon whose point has no agreement is skipped"
    assert stats["empty"] == 1 and read_mask("empty").max() == 0, "annotated image without MA -> empty mask"
    assert not (C.MASK_DIR / "never_annotated.png").exists(), "never-annotated image must get no mask"


def test_specimen_ids_read_as_text(env):
    """Steel types '01' and '1' are different steels: they must not merge into one specimen."""
    rows = [{"image_name": f"x{i}.png", "sample_id": sid} for i, sid in enumerate(["01", "1", "2", "3", "4", "5"] * 2)]
    write_masks_and_meta(rows)
    split_data.make_split()
    assert pd.read_csv(C.SPLIT_FILE, dtype={"sample_id": str}).sample_id.nunique() == 6


def test_both_agreement_columns_set_is_rejected(env, monkeypatch):
    monkeypatch.setattr(C, "COL_EXPERT", "expert")
    save_img("x.png", 20, 20)
    write_polys([{"image_name": "x", "expert": "A", "polygon": square(1, 1, 5, 5), "n_experts": 1}])
    with pytest.raises(ValueError, match="only one"):
        make_masks.build_masks()


def test_majority_means_more_than_half():
    assert list(majority(np.array([0, 85, 128, 170, 191, 255], np.uint8))) == [False, False, False, True, True, True]


def test_two_experts_half_agreement_is_not_majority(env, monkeypatch):
    monkeypatch.setattr(C, "N_EXPERTS", 2)
    save_img("h.png", 50, 50)
    write_polys([{"image_name": "h", "polygon": square(5, 5, 30, 30), "n_experts": 1}])
    make_masks.build_masks()
    assert not majority(read_mask("h"))[15, 15]


# =========================================================================== image names
def test_subfolders_and_glob_characters(env):
    save_img("img[1]*.png", 40, 40, sub="sample_A")
    assert imageio_utils.find_image("img[1]*").name == "img[1]*.png"


def test_duplicate_stems_fail_loudly(env):
    save_img("d.png", 40, 40)
    save_img("d.tif", 40, 40)
    write_polys([{"image_name": "d", "polygon": square(1, 1, 9, 9), "n_experts": 3}])
    with pytest.raises(ValueError, match="several images"):
        make_masks.build_masks()


def test_name_with_and_without_extension_is_one_image(env):
    save_img("a.png", 60, 60)
    write_polys([{"image_name": "a", "polygon": square(0, 0, 10, 10), "n_experts": 3},
                 {"image_name": "A.PNG", "polygon": square(40, 40, 50, 50), "n_experts": 3}])
    assert make_masks.build_masks()["done"] == 1
    m = read_mask("a")
    assert m[5, 5] == 255 and m[45, 45] == 255


def test_mixed_case_names_match(env):
    save_img("img_01.png", 40, 40)
    write_polys([{"image_name": "IMG_01.PNG", "polygon": square(1, 1, 9, 9), "n_experts": 3}])
    assert make_masks.build_masks()["missing"] == 0


def test_image_folder_scanned_once(env, monkeypatch):
    for i in range(5):
        save_img(f"i{i}.png", 8, 8)
    calls = {"n": 0}
    orig = Path.rglob

    def counting(self, pat):
        calls["n"] += 1
        return orig(self, pat)

    monkeypatch.setattr(Path, "rglob", counting)
    for i in range(5):
        imageio_utils.find_image(f"i{i}")
    assert calls["n"] == 1


# =========================================================================== 16-bit images
def test_16bit_rescaled_to_full_range_not_clipped(tmp_path):
    p = tmp_path / "t16.png"
    Image.fromarray(np.array([[1000, 2000], [3000, 4000]], np.uint16)).save(p)
    g = imageio_utils.read_gray_uint8(p)
    assert g.dtype == np.uint8 and g.tolist() == [[0, 85], [170, 255]]
    rgb = tmp_path / "rgb.png"
    Image.fromarray(np.full((4, 4, 3), 200, np.uint8)).save(rgb)
    assert imageio_utils.read_gray_uint8(rgb).shape == (4, 4)


def test_palette_png_is_read_as_grey_levels(tmp_path):
    """The dataset's PNGs are palette ('P') images: read the grey value, not the palette index."""
    im = Image.new("P", (2, 2))
    im.putdata([0, 1, 2, 3])  # palette indices
    im.putpalette([200, 200, 200, 10, 10, 10, 90, 90, 90, 255, 255, 255] + [0] * 756)  # not a grey ramp
    im.save(tmp_path / "p.png")
    assert imageio_utils.read_gray_uint8(tmp_path / "p.png").tolist() == [[200, 10], [90, 255]]


# =========================================================================== zero-MA images
def test_images_without_ma_get_empty_masks_and_enter_the_split(env):
    for i in range(10):
        save_img(f"m{i}.png", 30, 30)
    save_img("empty.png", 30, 30)
    save_img("not_in_metadata.png", 30, 30)
    write_polys([{"image_name": f"m{i}", "polygon": square(1, 1, 9, 9), "n_experts": 3} for i in range(10)])
    pd.DataFrame([{"image_name": f"m{i}.png", "sample_id": f"S{i}"} for i in range(10)]
                 + [{"image_name": "empty.png", "sample_id": "S0"}]).to_csv(C.METADATA_CSV, index=False)
    stats = make_masks.build_masks()
    assert stats["empty"] == 1 and read_mask("empty").max() == 0
    assert not (C.MASK_DIR / "not_in_metadata.png").exists(), "only images listed in the metadata"
    split_data.make_split()
    assert "empty" in set(pd.read_csv(C.SPLIT_FILE).stem)


def test_images_without_ma_can_be_switched_off(env, monkeypatch):
    monkeypatch.setattr(C, "INCLUDE_IMAGES_WITHOUT_POLYGONS", False)
    save_img("m.png", 30, 30)
    save_img("empty.png", 30, 30)
    write_polys([{"image_name": "m", "polygon": square(1, 1, 9, 9), "n_experts": 3}])
    pd.DataFrame([{"image_name": n, "sample_id": "S0"} for n in ("m.png", "empty.png")]).to_csv(
        C.METADATA_CSV, index=False)
    assert make_masks.build_masks()["empty"] == 0


# =========================================================================== splitting
def test_split_by_specimen_no_leak_no_duplicates(env):
    counts = [40, 3, 15, 1, 60, 7, 22, 9, 2, 30]  # very uneven, as a real dataset can be
    rows = [{"image_name": f"S{k}_{j}.png", "sample_id": f"S{k}"} for k, c in enumerate(counts) for j in range(c)]
    rows.append(dict(rows[0]))  # exact duplicate row
    write_masks_and_meta(rows)
    split_data.make_split()
    s = pd.read_csv(C.SPLIT_FILE)
    assert s.groupby("sample_id").split.nunique().max() == 1, "specimen in two splits"
    assert not s.stem.duplicated().any(), "image appears twice"
    per = s.groupby("split").sample_id.nunique()
    assert per["test"] == 2 and per["val"] == 2 and per["train"] == 6


def test_split_stratified_by_temperature(env, monkeypatch):
    monkeypatch.setattr(C, "COL_TEMPERATURE", "temperature")
    rows = [{"image_name": f"S{k}_{j}.png", "sample_id": f"S{k}", "temperature": 400 if k < 5 else 500}
            for k in range(10) for j in range(3)]
    write_masks_and_meta(rows)
    split_data.make_split()
    s = pd.read_csv(C.SPLIT_FILE)
    per = s.groupby(["split", "temperature"]).sample_id.nunique()
    for part in ("test", "val"):
        assert per[(part, 400)] == 1 and per[(part, 500)] == 1, "both temperatures tested and validated"
    assert s.groupby("sample_id").split.nunique().max() == 1


def test_split_missing_column_fails_loudly(env, monkeypatch):
    write_masks_and_meta([{"image_name": f"x{i}.png", "sample_id": f"S{i}"} for i in range(6)])
    monkeypatch.setattr(C, "COL_IMAGE", "file")
    with pytest.raises(KeyError):
        split_data.make_split()


def test_split_fewer_than_5_specimens_fails(env):
    write_masks_and_meta([{"image_name": f"x{i}.png", "sample_id": f"S{i % 3}"} for i in range(9)])
    with pytest.raises(ValueError):
        split_data.make_split()


def test_image_level_id_as_specimen_is_rejected(env):
    write_masks_and_meta([{"image_name": f"x{i}.png", "sample_id": f"IMG{i}"} for i in range(60)])
    with pytest.raises(ValueError, match="image-level"):
        split_data.make_split()


def test_missing_specimen_is_rejected(env):
    rows = [{"image_name": f"x{i}.png", "sample_id": f"S{i % 6}"} for i in range(12)]
    rows += [{"image_name": f"y{i}.png", "sample_id": None} for i in range(4)]
    write_masks_and_meta(rows)
    with pytest.raises(ValueError, match="no specimen"):
        split_data.make_split()


def test_image_under_two_specimens_is_rejected(env):
    rows = [{"image_name": f"x{i}.png", "sample_id": f"S{i}"} for i in range(6)]
    rows.append({"image_name": "x0.png", "sample_id": "S5"})
    write_masks_and_meta(rows)
    with pytest.raises(ValueError, match="two specimens"):
        split_data.make_split()


def test_split_is_deterministic(env):
    write_masks_and_meta([{"image_name": f"x{i}.png", "sample_id": f"S{i % 10}"} for i in range(30)])
    split_data.make_split()
    a = pd.read_csv(C.SPLIT_FILE)
    split_data.make_split()
    assert a.equals(pd.read_csv(C.SPLIT_FILE))


# =========================================================================== patches
def test_small_and_thin_images_are_padded():
    for h, w in [(100, 150), (10, 1000), (256, 255)]:
        sp = PatchSampler([(np.ones((h, w), np.uint8), np.zeros((h, w), np.uint8))], patch=256)
        a, b = sp.sample(0, np.random.default_rng(0))
        assert a.shape == b.shape == (256, 256)
    assert pad_to(np.ones((300, 300), np.uint8), 256).shape == (300, 300)


def test_ma_aware_sampling_raises_positive_rate():
    mask = np.zeros((2000, 2000), np.uint8)
    mask[1000:1020, 1000:1020] = 255  # 0.01 % MA
    sp = PatchSampler([(np.zeros_like(mask), mask)], patch=256, pos_fraction=0.5)
    rng = np.random.default_rng(0)
    rate = np.mean([(sp.sample(0, rng)[1] > 127).any() for _ in range(400)])
    assert 0.4 < rate < 0.7, rate  # uniform crops would contain MA only ~2 % of the time


def test_image_and_mask_get_same_augmentation():
    img = (np.arange(256 * 256) % 251).reshape(256, 256).astype(np.uint8)
    sp = PatchSampler([(img, img.copy())], patch=256)
    rng = np.random.default_rng(3)
    for _ in range(20):
        a, b = sp.sample(0, rng)
        assert np.array_equal(a, b)


def test_worker_rng_comes_from_torch_seed():
    src = (SRC / "train.py").read_text()
    assert "torch.randint" in src and "random.random" not in src and "random.randint" not in src


# =========================================================================== inference / tiling
def _fake_torch():
    class W:
        def __init__(self, a): self.a = np.asarray(a)
        def to(self, *_): return self
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.a
        def __getitem__(self, k): return W(self.a[k])

    class NoGrad:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    t = types.ModuleType("torch")
    t.from_numpy, t.no_grad = W, NoGrad
    t.sigmoid = lambda w: W(1 / (1 + np.exp(-w.a)))
    return t, W


def test_tiled_inference_covers_every_pixel(monkeypatch):
    fake, W = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    from inference import predict_prob

    class Model:
        def __init__(self): self.shapes = []
        def eval(self): pass
        def __call__(self, t):
            self.shapes.append(t.a.shape)
            return W(np.full((1, 1) + t.a.shape[2:], 50.0))  # sigmoid -> 1.0

    for h, w in [(768, 1024), (300, 200), (1536, 2048), (513, 1000)]:
        m = Model()
        p = predict_prob(m, np.zeros((h, w), np.uint8), "cpu")
        assert p.shape == (h, w) and np.allclose(p, 1.0), "every pixel predicted, no crop to /32"
        assert all(s == (1, 3, 512, 512) for s in m.shapes)


def test_tile_starts():
    for length in (512, 513, 768, 1024, 1536, 2048, 4000):
        st = tile_starts(length, 512, 448)
        assert st[0] == 0 and st[-1] + 512 == length and all(0 < b - a <= 448 for a, b in zip(st, st[1:]))


# =========================================================================== metrics
def test_iou_edge_cases():
    z = np.zeros((10, 10), bool)
    fp = z.copy(); fp[0, 0] = True
    assert all(np.isnan(v) for v in iou_dice(z, z)), "both empty -> NaN (undefined), not 1.0"
    assert iou_dice(fp, z) == (0.0, 0.0), "false alarm on an MA-free image is penalised"
    assert area_fraction(fp) == 0.01


def _row(spec, pred, truth):
    iou = iou_dice(pred, truth)[0]
    from metrics import confusion
    return {"specimen": spec, **confusion(pred, truth), "iou": iou}


def test_summarize_pooled_vs_per_image_and_area_fraction():
    t1 = np.zeros((100, 100), bool); t1[:50] = True          # big island, found
    t2 = np.zeros((100, 100), bool); t2[0, 0] = True         # tiny island, missed
    t3 = np.zeros((100, 100), bool)                          # MA-free image, 100 false-alarm pixels
    p3 = t3.copy(); p3[:1] = True
    df = pd.DataFrame([_row("A", t1, t1), _row("A", np.zeros_like(t2), t2), _row("B", p3, t3)])
    spec, overall = summarize(df)
    assert spec.loc["A", "iou_ma_mean_per_image"] == 0.5
    assert spec.loc["A", "iou_ma_pooled"] == 5000 / 5001
    assert spec.loc["B", "iou_ma_pooled"] == 0.0, "false alarms on an MA-free specimen count"
    assert spec.loc["A", "ma_fraction_true"] == 5001 / 20000
    assert np.isclose(spec.loc["B", "ma_fraction_abs_error"], 0.01)
    assert np.isclose(spec.loc["B", "iou_background_pooled"], 0.99)
    assert overall["test_specimens"] == 2 and overall["test_images"] == 3
    assert np.isclose(overall["iou_ma_pooled"], 5000 / 5101)
    assert overall["suspicious"] is True  # > 0.9 is flagged for re-checking
    json.dumps(overall)  # must be writable as test_summary.json


# =========================================================================== leakage / claims (static)
def test_test_split_never_used_in_training():
    src = (SRC / "train.py").read_text()
    assert '"test"' not in src and "'test'" not in src


def test_predict_figure_prints_no_number():
    src = (SRC / "predict_figure.py").read_text()
    assert "pred.mean()" not in src and ":.3f" not in src


def test_readme_states_licence_metrics_and_ma_not_ra():
    readme = (ROOT / "README.md").read_text().lower()
    assert "licence: cc0" in readme
    assert "pooled" in readme and "per-image" in readme and "area fraction" in readme
    assert "not pure retained austenite" in readme


def test_requirements_have_versions():
    lines = [l.split("#")[0].strip() for l in (ROOT / "requirements.txt").read_text().splitlines()]
    unpinned = [l for l in lines if l and not any(op in l for op in ("==", ">=", "<"))]
    assert not unpinned, f"unpinned: {unpinned}"


def test_gitignore_excludes_data_weights_and_results():
    gi = (ROOT / ".gitignore").read_text().split()
    assert "data/" in gi and "*.pt" in gi


# =========================================================================== island size and shape
def test_island_stats_on_known_shapes():
    from metrics import island_stats
    m = np.zeros((100, 100), bool)
    m[10:20, 10:50] = True    # 10 x 40 block: area 400, aspect ratio 4, convex
    m[60:90, 60:90] = True    # 30 x 30 square: aspect ratio 1
    m[95, 5:8] = True         # 3-pixel speck: below MIN_ISLAND_AREA, not an island
    t = island_stats(m).sort_values("area_px").reset_index(drop=True)
    assert len(t) == 2
    assert t.area_px.tolist() == [400, 900]
    assert np.allclose(t.aspect_ratio, [4.0, 1.0])
    assert np.allclose(t.solidity, 1.0)
    assert np.isclose(t.eq_diameter_px[1], np.sqrt(4 * 900 / np.pi))


def test_island_stats_l_shape_is_not_solid_and_empty_mask():
    from metrics import island_stats
    m = np.zeros((60, 60), bool)
    m[10:50, 10:20] = True
    m[40:50, 10:50] = True    # L-shape: concave, so solidity clearly below 1
    t = island_stats(m)
    assert len(t) == 1 and 0.4 < t.solidity[0] < 0.75
    assert island_stats(np.zeros((20, 20), bool)).empty


# =========================================================================== QA fixes
def test_unreadable_point_is_skipped_not_fatal(env, monkeypatch):
    """One malformed point in the polygon CSV must not stop the whole mask run."""
    poi_csv = C.RAW_DIR / "poi.csv"
    monkeypatch.setattr(C, "COL_AGREEMENT", None)
    monkeypatch.setattr(C, "CSV_SEP", ";")
    monkeypatch.setattr(C, "POI_CSV", poi_csv)
    save_img("a.png", 40, 40)
    pd.DataFrame([
        {"image_name": "a.png", "point": "(5, 5)", "polygon": "[(0, 0), (20, 0), (20, 20), (0, 20)]"},
        {"image_name": "a.png", "point": "(12, ", "polygon": "[(25, 25), (35, 25), (35, 35)]"},  # broken
    ]).to_csv(C.POLYGON_CSV, sep=";", index=False)
    pd.DataFrame([{"image_name": "a.png", "A": "[]", "B": "[]", "C": "[]",
                   "doubleAgreement": "[(5, 5), (oops", "tripleAgreement": "[(5, 5)]"}]  # broken cell too
                 ).to_csv(poi_csv, sep=";", index=False)
    stats = make_masks.build_masks()
    assert stats["done"] == 1 and stats["skipped"] == 1
    assert read_mask("a")[10, 10] == 255


def test_group_scores_by_temperature():
    from metrics import confusion, group_scores
    t = np.zeros((10, 10), bool); t[:5] = True
    rows = [{"specimen": "12", "temperature": 400, **confusion(t, t), "iou": 1.0},
            {"specimen": "12", "temperature": 500, **confusion(np.zeros_like(t), t), "iou": 0.0},
            {"specimen": "2", "temperature": 400, **confusion(t, t), "iou": 1.0}]
    g = group_scores(pd.DataFrame(rows), "temperature")
    assert g.loc[400, "iou_ma_pooled"] == 1.0 and g.loc[500, "iou_ma_pooled"] == 0.0
    assert g.loc[400, "images"] == 2
    both = group_scores(pd.DataFrame(rows), ["specimen", "temperature"])
    assert both.loc[("12", 500), "iou_ma_pooled"] == 0.0 and len(both) == 3


def test_split_saves_temperature_and_a_results_copy(env, monkeypatch):
    monkeypatch.setattr(C, "COL_TEMPERATURE_REPORT", "temperature")
    write_masks_and_meta([{"image_name": f"x{i}.png", "sample_id": f"S{i % 10}",
                           "temperature": 400 if i % 3 else 500} for i in range(30)])
    split_data.make_split()
    s = pd.read_csv(C.SPLIT_FILE)
    assert "temperature" in s.columns
    assert (C.RESULTS_DIR / "splits.csv").read_text() == C.SPLIT_FILE.read_text()
