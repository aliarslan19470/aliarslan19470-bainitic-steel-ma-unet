"""Tiled inference with overlap, so large SEM images never need to fit on the GPU at once."""
import numpy as np

from imageio_utils import to_model_input


def tile_starts(length, tile, step):
    """Start positions that cover 0..length with tiles of size `tile` (last tile ends exactly at length)."""
    starts = list(range(0, max(length - tile, 0) + 1, step))
    if starts[-1] != max(length - tile, 0):
        starts.append(max(length - tile, 0))
    return starts


def predict_prob(model, gray_uint8, device, tile=512, overlap=64):
    """Return an HxW probability map for the MA class. Works for any image size."""
    import torch  # imported here so the tiling helper above can be tested without PyTorch

    h, w = gray_uint8.shape
    ph, pw = max(h, tile), max(w, tile)
    padded = np.zeros((ph, pw), dtype=np.uint8)
    padded[:h, :w] = gray_uint8
    x = to_model_input(padded)
    prob = np.zeros((ph, pw), dtype=np.float32)
    count = np.zeros((ph, pw), dtype=np.float32)
    step = tile - overlap
    model.eval()
    with torch.no_grad():
        for y in tile_starts(ph, tile, step):
            for x0 in tile_starts(pw, tile, step):
                t = torch.from_numpy(x[None, :, y:y + tile, x0:x0 + tile]).to(device)
                p = torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
                prob[y:y + tile, x0:x0 + tile] += p
                count[y:y + tile, x0:x0 + tile] += 1
    return (prob / np.maximum(count, 1))[:h, :w]
