"""Patch sampling with NumPy only (no PyTorch), so it can be tested anywhere.

Fixes over the first version:
- images and masks stay uint8 (4x less RAM than float32)
- images smaller than the patch are padded instead of crashing
- about half of the patches are centred on MA pixels, so the rare class is actually seen
- randomness comes from a NumPy Generator passed in, so DataLoader workers do not repeat crops
"""
import numpy as np

import config as C
from imageio_utils import find_image, read_gray_uint8
from metrics import majority

MAX_POS_COORDS = 5000  # positive pixel positions kept per image for MA-centred sampling


def load_pair_uint8(stem):
    """Image and soft mask for one stem, both uint8 HxW. Mask 255 = all experts agree."""
    img = read_gray_uint8(find_image(stem))
    mask = read_gray_uint8(C.MASK_DIR / f"{stem}.png")
    if img.shape != mask.shape:
        raise ValueError(f"{stem}: image {img.shape} and mask {mask.shape} differ in size")
    return img, mask


def pad_to(arr, size):
    """Zero-pad so both sides are at least `size` (zeros in the mask mean no MA)."""
    h, w = arr.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph == 0 and pw == 0:
        return arr
    return np.pad(arr, ((0, ph), (0, pw)), mode="constant")


class PatchSampler:
    def __init__(self, pairs, patch=None, pos_fraction=0.5, rng_seed=0):
        self.patch = patch or C.PATCH
        self.pos_fraction = pos_fraction
        self.pairs, self.pos = [], []
        rng = np.random.default_rng(rng_seed)
        for img, mask in pairs:
            img, mask = pad_to(img, self.patch), pad_to(mask, self.patch)
            ys, xs = np.nonzero(majority(mask))  # more than half of the experts = positive
            if len(ys) > MAX_POS_COORDS:
                keep = rng.choice(len(ys), MAX_POS_COORDS, replace=False)
                ys, xs = ys[keep], xs[keep]
            self.pairs.append((img, mask))
            self.pos.append(np.stack([ys, xs], 1) if len(ys) else None)

    def sample(self, idx, rng, augment=True):
        """Return (image patch uint8, mask patch uint8) for image `idx`."""
        img, mask = self.pairs[idx]
        h, w = img.shape
        p = self.patch
        pos = self.pos[idx]
        if pos is not None and rng.random() < self.pos_fraction:
            cy, cx = pos[rng.integers(len(pos))]
            y = int(np.clip(cy - p // 2, 0, h - p))
            x = int(np.clip(cx - p // 2, 0, w - p))
        else:
            y, x = int(rng.integers(0, h - p + 1)), int(rng.integers(0, w - p + 1))
        a, b = img[y:y + p, x:x + p], mask[y:y + p, x:x + p]
        if augment:  # flips and 90-degree turns only: an SEM image has no "up"
            k = int(rng.integers(0, 4))
            a, b = np.rot90(a, k), np.rot90(b, k)
            if rng.random() < 0.5:
                a, b = np.fliplr(a), np.fliplr(b)
        return np.ascontiguousarray(a), np.ascontiguousarray(b)
