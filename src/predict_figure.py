"""Optional (proposal step 2): qualitative check on a published SEM figure.

Usage: python src/predict_figure.py path/to/cropped_figure_panel.png
Crop ONE SEM panel from a published figure, removing scale bars and labels first.
There is no ground truth, and the pixel size, contrast and JPEG compression of a published
figure differ from the training images (4000x SEM), so this prints NO number: it only saves
an overlay to look at.
"""
import sys
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

import config as C
from imageio_utils import read_gray_uint8
from inference import predict_prob


def main(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(C.ENCODER, encoder_weights=None, classes=1).to(device)
    model.load_state_dict(torch.load(C.RESULTS_DIR / "best_unet.pt", map_location=device))
    img = read_gray_uint8(path)
    pred = predict_prob(model, img, device) > 0.5
    rgb = np.repeat(img[..., None], 3, 2)
    rgb[pred] = [240, 200, 0]
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / f"figure_check_{Path(path).stem}.png"
    Image.fromarray(rgb).save(out)
    print(f"qualitative overlay saved (no score: no ground truth, unknown magnification) -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python src/predict_figure.py path/to/panel.png")
    main(sys.argv[1])
