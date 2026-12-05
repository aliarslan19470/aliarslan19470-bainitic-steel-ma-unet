"""Step 1b: LOOK at a few masks on top of their images before training.

Saves results/mask_check/<stem>.png: the SEM image with mask outlines drawn in colour
(yellow = majority of experts, cyan = fewer than half). If outlines do not sit on the MA
islands (e.g. all squeezed into one corner), fix POLY_COORD_SIZE in config.py first.
"""
import sys

import cv2
import numpy as np

import config as C
from imageio_utils import find_image, read_gray_uint8
from metrics import majority


def main(n=3):
    keys = sorted(p.stem for p in C.MASK_DIR.glob("*.png"))
    if not keys:
        sys.exit("no masks found: run make_masks.py first")
    rng = np.random.default_rng(C.SEED)
    out_dir = C.RESULTS_DIR / "mask_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in rng.choice(keys, min(n, len(keys)), replace=False):
        img = read_gray_uint8(find_image(key))
        mask = read_gray_uint8(C.MASK_DIR / f"{key}.png")
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for region, colour in ((mask > 0, (255, 255, 0)), (majority(mask), (0, 220, 255))):  # BGR
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, contours, -1, colour, 2)
        cv2.imwrite(str(out_dir / f"{key}.png"), rgb)
        print(f"{key}: MA fraction (majority) = {majority(mask).mean():.3f} -> {out_dir / (key + '.png')}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
