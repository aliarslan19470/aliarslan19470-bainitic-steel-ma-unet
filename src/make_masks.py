"""Step 1: turn expert polygons into masks.

Each mask is an 8-bit PNG whose value is the FRACTION OF EXPERTS who marked the pixel as MA,
times 255 (0 = nobody, 255 = all experts). This keeps expert disagreement as a soft label.
How the fraction is computed depends on what the dataset provides (see config.py):
- COL_AGREEMENT: each polygon carries the number of experts who drew it -> value = n / N_EXPERTS
- COL_EXPERT:    each expert's polygons are separate rows -> one mask per expert, then averaged
- neither:       every polygon counts as MA (union of experts, hard 0/255 labels)
"""
import ast
import re

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import config as C
from imageio_utils import all_image_keys, find_image, stem_key

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"  # 10, -3.5, .5, 1e-3
SCALE_WARNING_EXTENT = 0.6  # polygons never reaching past 60 % of width AND height -> suspicious


def parse_polygons(value):
    """Return a list of outer rings (Nx2 arrays). Accepts WKT POLYGON / POLYGON Z / MULTIPOLYGON
    (holes are ignored: MA islands are filled) or a Python list '[(x, y), ...]'."""
    s = str(value).strip()
    if not s or s.lower() == "nan":
        raise ValueError("empty polygon")
    up = s.upper()
    if up.startswith("POLYGON") or up.startswith("MULTIPOLYGON"):
        body = s[s.index("("):]
        # split into polygons, then keep the first (outer) ring of each
        polys = re.split(r"\)\s*\)\s*,\s*\(\s*\(", body) if up.startswith("MULTIPOLYGON") else [body]
        out = []
        for poly in polys:
            outer = poly.strip("() ").split(")")[0].strip("( ")
            pts = [tuple(map(float, re.findall(NUM, p))) for p in outer.split(",") if re.findall(NUM, p)]
            out.append(np.array([p[:2] for p in pts], dtype=np.float32))
    else:
        pts = [tuple(map(float, p)) for p in ast.literal_eval(s)]
        out = [np.array([p[:2] for p in pts], dtype=np.float32)]
    out = [r for r in out if len(r) >= 3]
    if not out:
        raise ValueError("polygon has fewer than 3 points")
    return out


def agreement_fraction(row):
    """Fraction of experts (0..1] for one polygon row. Raises ValueError for impossible values."""
    if C.COL_AGREEMENT is None:
        return 1.0
    n = float(row[C.COL_AGREEMENT])
    if not np.isfinite(n) or not 1 <= n <= C.N_EXPERTS:
        raise ValueError(f"agreement {row[C.COL_AGREEMENT]!r} not in 1..{C.N_EXPERTS}")
    return n / C.N_EXPERTS


def rasterise(group, w, h, stats):
    """Fill the polygons of one image into a float mask (values 0..1)."""
    sx = w / C.POLY_COORD_SIZE[0] if C.POLY_COORD_SIZE else 1.0
    sy = h / C.POLY_COORD_SIZE[1] if C.POLY_COORD_SIZE else 1.0
    layers = {}  # one layer per expert (or a single layer if experts are not identified)
    for _, row in group.iterrows():
        try:
            rings = parse_polygons(row[C.COL_POLYGON])
            value = agreement_fraction(row)
        except (ValueError, SyntaxError, TypeError) as e:
            stats["skipped"] += 1
            print(f"  skipped polygon in {row[C.COL_IMAGE]}: {e}")
            continue
        expert = row[C.COL_EXPERT] if C.COL_EXPERT else "all"
        layer = layers.setdefault(expert, np.zeros((h, w), dtype=np.float32))
        for ring in rings:
            ring = ring * np.array([sx, sy], dtype=np.float32)
            if ring[:, 0].max() > w * 1.02 or ring[:, 1].max() > h * 1.02 or ring.min() < -0.02 * max(w, h):
                stats["outside"] += 1
            stats["max_x"] = max(stats["max_x"], float(ring[:, 0].max()) / w)
            stats["max_y"] = max(stats["max_y"], float(ring[:, 1].max()) / h)
            filled = np.zeros_like(layer)
            cv2.fillPoly(filled, [np.round(ring).astype(np.int32)], value)
            np.maximum(layer, filled, out=layer)  # overlapping polygons: keep the higher agreement
    if not layers:
        return np.zeros((h, w), dtype=np.float32)
    if C.COL_EXPERT:  # fraction of experts who marked each pixel
        return sum(layers.values()) / C.N_EXPERTS
    return layers["all"]


def save_mask(key, mask):
    Image.fromarray(np.round(np.clip(mask, 0, 1) * 255).astype(np.uint8)).save(C.MASK_DIR / f"{key}.png")


def build_masks():
    df = pd.read_csv(C.POLYGON_CSV)
    if C.COL_AGREEMENT and C.COL_EXPERT:
        raise ValueError("set COL_AGREEMENT or COL_EXPERT in config.py, not both")
    needed = [C.COL_IMAGE, C.COL_POLYGON] + [c for c in (C.COL_AGREEMENT, C.COL_EXPERT) if c]
    for col in needed:
        if col not in df.columns:
            raise KeyError(f"column '{col}' not in {C.POLYGON_CSV.name}; columns are {list(df.columns)}")
    if C.COL_EXPERT and df[C.COL_EXPERT].nunique() != C.N_EXPERTS:
        print(f"WARNING: {df[C.COL_EXPERT].nunique()} expert ids found but N_EXPERTS = {C.N_EXPERTS}")
    if not (C.COL_AGREEMENT or C.COL_EXPERT):
        print("NOTE: no expert-agreement column set: masks are the union of all polygons (hard labels).")

    C.MASK_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"done": 0, "missing": 0, "skipped": 0, "outside": 0, "empty": 0, "max_x": 0.0, "max_y": 0.0}
    sizes = {}
    df["_key"] = df[C.COL_IMAGE].map(stem_key)  # 'a', 'a.png', 'A.PNG' are the same image
    for key, group in df.groupby("_key"):
        try:
            img_path = find_image(key)
        except FileNotFoundError:
            stats["missing"] += 1
            continue
        w, h = Image.open(img_path).size
        sizes[(w, h)] = sizes.get((w, h), 0) + 1
        save_mask(key, rasterise(group, w, h, stats))
        stats["done"] += 1

    if C.INCLUDE_IMAGES_WITHOUT_POLYGONS and C.METADATA_CSV.exists():
        meta = pd.read_csv(C.METADATA_CSV)
        if C.COL_IMAGE in meta.columns:
            listed = set(meta[C.COL_IMAGE].map(stem_key)) & all_image_keys()
            for key in sorted(listed - set(df["_key"])):
                w, h = Image.open(find_image(key)).size
                sizes[(w, h)] = sizes.get((w, h), 0) + 1
                save_mask(key, np.zeros((h, w), dtype=np.float32))
                stats["empty"] += 1

    stats["scale_warning"] = bool(stats["done"]) and max(stats["max_x"], stats["max_y"]) < SCALE_WARNING_EXTENT
    print(f"masks written: {stats['done']} with MA, {stats['empty']} without MA (all-zero); "
          f"images missing: {stats['missing']}; polygons skipped: {stats['skipped']}; "
          f"polygons outside the image: {stats['outside']}")
    print("image sizes (width x height: count):",
          ", ".join(f"{w}x{h}: {n}" for (w, h), n in sorted(sizes.items())))
    print(f"polygons reach {stats['max_x']:.0%} of the image width and {stats['max_y']:.0%} of the height")
    if stats["empty"]:
        print("NOTE: check that the all-zero images were annotated and contain no MA (not just unannotated).")
    if stats["outside"] or stats["scale_warning"]:
        print("WARNING: polygons do not fit the images. Check POLY_COORD_SIZE in config.py "
              "(annotation coordinates may use a different image size), then run check_masks.py.")
    return stats


if __name__ == "__main__":
    build_masks()
