"""Step 4: score the best model on the TEST specimens it has never seen.

Writes to RESULTS_DIR:
- test_per_image.csv     pixel counts, IoU, Dice and MA area fraction for every test image
- test_per_specimen.csv  pooled IoU (MA and background), Dice, MA area-fraction error per specimen
- test_per_temperature.csv the same per transformation temperature (all test steels, then per steel)
- test_summary.json      the numbers for the README table
- overlays/              2 images per specimen: yellow = correct, red = false alarm, green = missed
Truth = majority of experts. Metric definitions: see metrics.py and the README.
"""
import json

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image

import config as C
from inference import predict_prob
from metrics import area_fraction, confusion, group_scores, iou_dice, majority, summarize
from patches import load_pair_uint8

OVERLAYS_PER_SPECIMEN = 2


def overlay(img_uint8, truth, pred):
    rgb = np.repeat(img_uint8[..., None], 3, 2)
    rgb[truth & ~pred] = [0, 200, 0]   # missed by the model
    rgb[pred & ~truth] = [220, 0, 0]   # false alarm
    rgb[pred & truth] = [240, 200, 0]  # correct
    return Image.fromarray(rgb)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(C.ENCODER, encoder_weights=None, classes=1).to(device)
    model.load_state_dict(torch.load(C.RESULTS_DIR / "best_unet.pt", map_location=device))
    model.eval()

    split = pd.read_csv(C.SPLIT_FILE, dtype={C.COL_SPECIMEN: str})
    test = split[split.split == "test"]
    if test.empty:
        raise ValueError("no test images in splits.csv")
    out_dir = C.RESULTS_DIR / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    temperature = next((c for c in (C.COL_TEMPERATURE, C.COL_TEMPERATURE_REPORT) if c and c in test.columns), None)
    rows, saved = [], {}
    for _, r in test.iterrows():
        img, mask = load_pair_uint8(r["stem"])
        pred = predict_prob(model, img, device) > 0.5
        truth = majority(mask)
        iou, dsc = iou_dice(pred, truth)
        rows.append({"stem": r["stem"], "specimen": r[C.COL_SPECIMEN],
                     **({"temperature": r[temperature]} if temperature else {}), **confusion(pred, truth),
                     "iou": iou, "dice": dsc,
                     "ma_fraction_true": area_fraction(truth), "ma_fraction_pred": area_fraction(pred)})
        spec = r[C.COL_SPECIMEN]
        if saved.get(spec, 0) < OVERLAYS_PER_SPECIMEN:
            overlay(img, truth, pred).save(out_dir / f"{r['stem']}.png")
            saved[spec] = saved.get(spec, 0) + 1

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "test_per_image.csv", index=False)
    spec, overall = summarize(df)
    spec.to_csv(C.RESULTS_DIR / "test_per_specimen.csv")
    (C.RESULTS_DIR / "test_summary.json").write_text(json.dumps(overall, indent=2))
    print(spec.round(3).to_string())
    if temperature:  # the proposal's success rule is per temperature: report it
        # one block for all test steels together, then one block per steel
        by_temp = pd.concat({"all": group_scores(df, "temperature"),
                             **{str(s): group_scores(g, "temperature") for s, g in df.groupby("specimen")}},
                            names=["specimen"])
        by_temp.to_csv(C.RESULTS_DIR / "test_per_temperature.csv")
        print(by_temp.round(3).to_string())
    print(json.dumps(overall, indent=2))
    if overall["suspicious"]:
        print("WARNING: pooled test IoU > 0.9 is unusually high for MA islands. Before reporting it, "
              "re-check mask alignment (check_masks.py) and that no specimen is in two splits.")


if __name__ == "__main__":
    main()
