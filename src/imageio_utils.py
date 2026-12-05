"""Shared image loading. Images are kept as uint8 to save memory (float32 would need 4x more RAM)."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

import config as C

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
IMAGE_SUFFIXES = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def stem_key(name) -> str:
    """'Sub/IMG_01.PNG' -> 'img_01': the key used to match images, polygons, metadata and masks."""
    return Path(str(name)).stem.lower()


@lru_cache(maxsize=None)
def _image_index(folder: str):
    """Scan the image folder (and sub-folders) ONCE: stem key -> list of paths."""
    index = {}
    for p in Path(folder).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(stem_key(p.name), []).append(p)
    return index


def all_image_keys():
    return set(_image_index(str(C.IMAGE_DIR)))


def find_image(stem):
    """Find exactly one image for a stem (case-insensitive, sub-folders too). Fails loudly otherwise."""
    hits = _image_index(str(C.IMAGE_DIR)).get(stem_key(stem), [])
    if not hits:
        raise FileNotFoundError(f"no image found for '{stem}' under {C.IMAGE_DIR}")
    if len(hits) > 1:
        raise ValueError(f"several images share the name '{stem}': {hits}")
    return hits[0]


def read_gray_uint8(path):
    """Read any image as 8-bit grayscale. 16-bit images are rescaled to 0..255, not clipped."""
    im = Image.open(path)
    arr = np.array(im)
    if arr.ndim == 3 or im.mode == "P":  # colour, or palette image (the dataset's PNGs are palette PNGs)
        arr = np.array(im.convert("L"))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        lo, hi = arr.min(), arr.max()
        arr = np.round((arr - lo) / max(hi - lo, 1e-12) * 255).astype(np.uint8)
    return arr


def to_model_input(gray_uint8):
    """uint8 HxW -> float32 3xHxW, normalised with ImageNet statistics (matches the encoder)."""
    x = gray_uint8.astype(np.float32) / 255.0
    x = np.repeat(x[None], 3, 0)
    return ((x - MEAN[:, None, None]) / STD[:, None, None]).astype(np.float32)
