"""Segmentation metrics for the MA class (and background), per image and per specimen.

Definitions used in the README:
- pooled IoU: sum of intersections / sum of unions over all pixels of a group of images.
  Large and small islands count by their area. This is the headline number.
- per-image IoU: IoU of each image, then averaged. Undefined (NaN) when an image has no MA in
  either truth or prediction; such images are left out of this average only.
- MA area fraction: MA pixels / all pixels; the error is |predicted - true| per specimen.
- Island size and shape (island_stats): per connected MA island, in pixels.
"""
import cv2
import numpy as np
import pandas as pd

MAJORITY_LEVEL = 128  # mask value 0..255 = fraction of experts x 255; > 128 means MORE than half


def majority(mask_uint8: np.ndarray) -> np.ndarray:
    """Truth used for evaluation: pixels marked by more than half of the experts.
    With 3 experts: 2/3 -> 170 (MA), 1/3 -> 85 (not). With 2 experts: 1/2 -> 128 (not)."""
    return mask_uint8 > MAJORITY_LEVEL


def confusion(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Pixel counts for boolean MA masks."""
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": int(pred.size) - tp - fp - fn}


def iou_dice(pred: np.ndarray, truth: np.ndarray):
    """pred, truth: boolean arrays for the MA class. Returns (IoU, Dice); NaN if both empty."""
    c = confusion(pred, truth)
    return _iou(c["tp"], c["fp"], c["fn"]), _dice(c["tp"], c["fp"], c["fn"])


def _iou(tp, fp, fn):
    return tp / (tp + fp + fn) if tp + fp + fn else float("nan")


def _dice(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def area_fraction(mask: np.ndarray) -> float:
    return float(mask.mean())


MIN_ISLAND_AREA = 20  # px; smaller specks are noise at 4000x and are not counted as islands
ISLAND_COLUMNS = ["area_px", "eq_diameter_px", "aspect_ratio", "solidity"]


def island_stats(mask: np.ndarray, min_area: int = MIN_ISLAND_AREA) -> pd.DataFrame:
    """Size and shape of every MA island (8-connected region) in a boolean mask, one row per island.
    area_px:        number of pixels
    eq_diameter_px: diameter of a circle with the same area
    aspect_ratio:   long / short side of the smallest rotated rectangle around the island (1 = equiaxed,
                    large = elongated, film-like)
    solidity:       area / area of its convex hull (1 = convex block, low = branched or irregular)
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    rows = []
    for i in range(1, n):  # label 0 is the background
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        contours, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        points = np.vstack(contours)
        (w, h) = cv2.minAreaRect(points)[1]
        w, h = w + 1, h + 1  # the rectangle runs through pixel centres; +1 gives the pixel extent
        hull = cv2.convexHull(points)
        # The hull also runs through pixel centres. Pixels covered = polygon area + perimeter / 2 + 1
        # (Pick's theorem), so a solid block gets solidity 1, as it should.
        hull_area = cv2.contourArea(hull) + cv2.arcLength(hull, True) / 2 + 1
        rows.append({"area_px": area, "eq_diameter_px": float(np.sqrt(4 * area / np.pi)),
                     "aspect_ratio": float(max(w, h) / min(w, h)), "solidity": float(min(area / hull_area, 1.0))})
    return pd.DataFrame(rows, columns=ISLAND_COLUMNS)


def group_scores(per_image: pd.DataFrame, by="specimen") -> pd.DataFrame:
    """Pooled scores per group of images: by specimen, by temperature, or by both (a list of columns).
    per_image needs columns: tp, fp, fn, tn, iou (per-image MA IoU) and the `by` column(s)."""
    by = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, g in per_image.groupby(by):
        tp, fp, fn, tn = (int(g[k].sum()) for k in ("tp", "fp", "fn", "tn"))
        total = tp + fp + fn + tn
        true_frac, pred_frac = (tp + fn) / total, (tp + fp) / total
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "images": len(g),
                     "iou_ma_pooled": _iou(tp, fp, fn), "iou_background_pooled": _iou(tn, fn, fp),
                     "dice_ma_pooled": _dice(tp, fp, fn), "iou_ma_mean_per_image": g["iou"].mean(),
                     "ma_fraction_true": true_frac, "ma_fraction_pred": pred_frac,
                     "ma_fraction_abs_error": abs(pred_frac - true_frac)})
    return pd.DataFrame(rows).set_index(by)


def summarize(per_image: pd.DataFrame):
    """per_image needs columns: specimen, tp, fp, fn, tn, iou (per-image MA IoU).
    Returns (per-specimen table, overall dict)."""
    spec = group_scores(per_image, "specimen")
    tp, fp, fn, tn = (int(per_image[k].sum()) for k in ("tp", "fp", "fn", "tn"))
    overall = {
        "test_specimens": int(len(spec)), "test_images": int(len(per_image)),
        "iou_ma_pooled": _iou(tp, fp, fn), "iou_background_pooled": _iou(tn, fn, fp),
        "dice_ma_pooled": _dice(tp, fp, fn),
        "iou_ma_per_specimen_mean": float(spec["iou_ma_pooled"].mean()),
        "iou_ma_per_specimen_std": float(spec["iou_ma_pooled"].std(ddof=0)),
        "iou_ma_worst_specimen": float(spec["iou_ma_pooled"].min()),
        "iou_ma_mean_per_image": float(per_image["iou"].mean()),
        "images_without_ma_in_truth_and_prediction": int(per_image["iou"].isna().sum()),
        "ma_fraction_abs_error_mean": float(spec["ma_fraction_abs_error"].mean()),
    }
    overall["suspicious"] = bool(overall["iou_ma_pooled"] > 0.9)
    return spec, overall
