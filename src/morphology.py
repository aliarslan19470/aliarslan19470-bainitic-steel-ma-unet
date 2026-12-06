"""Step 5: size and shape of MA islands on the TEST steels: model prediction vs. expert labels.

This is the measurement the proposal is about (fraction, size, shape of MA), done on the public data.
Writes to RESULTS_DIR:
- morphology_islands.csv   one row per island: image, steel, source (predicted / labelled), size, shape
- morphology_summary.csv   per steel and source: islands per image, medians, MA area fraction
- morphology.png           distributions of island size and aspect ratio, predicted vs. labelled
Sizes are in pixels: the dataset gives the magnification (4000x) but not the pixel size.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

import config as C
from inference import predict_prob
from metrics import ISLAND_COLUMNS, confusion, island_stats, majority
from patches import load_pair_uint8

matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt  # noqa: E402


def measure(model, test, device):
    islands, per_image = [], []
    for k, (_, r) in enumerate(test.iterrows()):
        img, mask = load_pair_uint8(r["stem"])
        pred = predict_prob(model, img, device) > 0.5
        truth = majority(mask)
        per_image.append({"stem": r["stem"], "steel": r[C.COL_SPECIMEN], **confusion(pred, truth),
                          "frac_predicted": pred.mean(), "frac_labelled": truth.mean()})
        for source, m in (("predicted", pred), ("labelled", truth)):
            t = island_stats(m)
            t.insert(0, "source", source)
            t.insert(0, "steel", r[C.COL_SPECIMEN])
            t.insert(0, "stem", r["stem"])
            if not t.empty:  # an image without islands adds no rows
                islands.append(t)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(test)} images")
    columns = ["stem", "steel", "source"] + ISLAND_COLUMNS
    table = pd.concat(islands, ignore_index=True) if islands else pd.DataFrame(columns=columns)
    return table, pd.DataFrame(per_image)


def summarize_islands(islands, per_image):
    rows = []
    n_images = per_image.groupby("steel").size()
    for (steel, source), g in islands.groupby(["steel", "source"]):
        frac = per_image.loc[per_image.steel == steel, f"frac_{source}"].mean()
        rows.append({"steel": steel, "source": source, "images": int(n_images[steel]), "islands": len(g),
                     "islands_per_image": len(g) / n_images[steel], "ma_area_fraction": frac,
                     "median_area_px": g.area_px.median(), "median_eq_diameter_px": g.eq_diameter_px.median(),
                     "median_aspect_ratio": g.aspect_ratio.median(), "median_solidity": g.solidity.median()})
    return pd.DataFrame(rows)


def plot(islands, path):
    steels = sorted(islands.steel.unique())
    fig, axes = plt.subplots(2, len(steels), figsize=(5.5 * len(steels), 7.5), squeeze=False)
    colours = {"labelled": "#1f6fb4", "predicted": "#e07b00"}
    for j, steel in enumerate(steels):
        g = islands[islands.steel == steel]
        for i, (col, label, bins) in enumerate((
                ("eq_diameter_px", "island size: equivalent diameter (px)", np.logspace(np.log10(5), 3, 30)),
                ("aspect_ratio", "island shape: aspect ratio (long / short)", np.linspace(1, 8, 29)))):
            ax = axes[i, j]
            for source in ("labelled", "predicted"):
                v = g.loc[g.source == source, col].clip(upper=bins[-1])
                ax.hist(v, bins=bins, histtype="step", linewidth=2, color=colours[source],
                        label=f"{source} (n = {len(v)})")
            if col == "eq_diameter_px":
                ax.set_xscale("log")
            ax.set_xlabel(label)
            ax.set_ylabel("number of islands")
            ax.set_title(f"test steel {steel}")
            ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(C.ENCODER, encoder_weights=None, classes=1).to(device)
    model.load_state_dict(torch.load(C.RESULTS_DIR / "best_unet.pt", map_location=device))
    split = pd.read_csv(C.SPLIT_FILE, dtype={C.COL_SPECIMEN: str})
    test = split[split.split == "test"]
    print(f"device: {device} | test images: {len(test)}")
    islands, per_image = measure(model, test, device)

    # sanity check: the same predictions must give the same pooled IoU as evaluate.py
    tp, fp, fn = (int(per_image[k].sum()) for k in ("tp", "fp", "fn"))
    print(f"pooled MA IoU from these predictions: {tp / (tp + fp + fn):.4f}")
    summary_file = C.RESULTS_DIR / "test_summary.json"
    if summary_file.exists():
        print(f"pooled MA IoU in test_summary.json:   {json.loads(summary_file.read_text())['iou_ma_pooled']:.4f}")

    summary = summarize_islands(islands, per_image)
    islands.to_csv(C.RESULTS_DIR / "morphology_islands.csv", index=False)
    summary.to_csv(C.RESULTS_DIR / "morphology_summary.csv", index=False)
    plot(islands, C.RESULTS_DIR / "morphology.png")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
