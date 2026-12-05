"""Segmentation metrics for the MA class (and background), per image and per specimen.

Definitions used in the README:
- pooled IoU: sum of intersections / sum of unions over all pixels of a group of images.
  Large and small islands count by their area. This is the headline number.
- per-image IoU: IoU of each image, then averaged. Undefined (NaN) when an image has no MA in
  either truth or prediction; such images are left out of this average only.
- MA area fraction: MA pixels / all pixels; the error is |predicted - true| per specimen.
"""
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


def summarize(per_image: pd.DataFrame):
    """per_image needs columns: specimen, tp, fp, fn, tn, iou (per-image MA IoU).
    Returns (per-specimen table, overall dict)."""
    rows = []
    for spec, g in per_image.groupby("specimen"):
        tp, fp, fn, tn = (int(g[k].sum()) for k in ("tp", "fp", "fn", "tn"))
        total = tp + fp + fn + tn
        true_frac, pred_frac = (tp + fn) / total, (tp + fp) / total
        rows.append({"specimen": spec, "images": len(g),
                     "iou_ma_pooled": _iou(tp, fp, fn), "iou_background_pooled": _iou(tn, fn, fp),
                     "dice_ma_pooled": _dice(tp, fp, fn), "iou_ma_mean_per_image": g["iou"].mean(),
                     "ma_fraction_true": true_frac, "ma_fraction_pred": pred_frac,
                     "ma_fraction_abs_error": abs(pred_frac - true_frac)})
    spec = pd.DataFrame(rows).set_index("specimen")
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
