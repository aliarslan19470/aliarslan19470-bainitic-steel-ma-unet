"""Step 3: train a U-Net on patches (run on Google Colab with a GPU).

Loss: binary cross-entropy against SOFT targets (fraction of experts) + Dice loss against the
MAJORITY label (more than half of the experts). The best checkpoint is chosen on the
validation specimens only (pooled IoU on full images, tiled inference); the test specimens
are never touched here.
A checkpoint (last.pt) is written every epoch; if the run stops, start it again to resume.
"""
import random

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

import config as C
from imageio_utils import to_model_input
from inference import predict_prob
from metrics import MAJORITY_LEVEL, confusion, majority
from patches import PatchSampler, load_pair_uint8


class Patches(Dataset):
    def __init__(self, stems, n_per_image, train=True):
        self.sampler = PatchSampler([load_pair_uint8(s) for s in stems], rng_seed=C.SEED)
        self.n, self.train = n_per_image, train

    def __len__(self):
        return len(self.sampler.pairs) * self.n

    def __getitem__(self, i):
        # torch gives every worker (and every epoch) a different seed, so crops never repeat
        rng = np.random.default_rng(torch.randint(0, 2**31 - 1, (1,)).item())
        a, b = self.sampler.sample(i // self.n, rng, augment=self.train)
        x = torch.from_numpy(to_model_input(a))
        y = torch.from_numpy(b[None].astype(np.float32) / 255.0)  # soft label 0..1
        return x, y


def validation_iou(model, pairs, device):
    """Pooled MA IoU over all validation pixels (truth = majority of experts)."""
    tp = fp = fn = 0
    for img, mask in pairs:
        c = confusion(predict_prob(model, img, device) > 0.5, majority(mask))
        tp, fp, fn = tp + c["tp"], fp + c["fp"], fn + c["fn"]
    return tp / (tp + fp + fn) if tp + fp + fn else float("nan")


def main():
    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    torch.backends.cudnn.benchmark = False      # reproducible convolutions
    torch.backends.cudnn.deterministic = True
    split = pd.read_csv(C.SPLIT_FILE, dtype={C.COL_SPECIMEN: str})
    train_s = split.loc[split.split == "train", "stem"].tolist()
    val_s = split.loc[split.split == "val", "stem"].tolist()
    if not train_s or not val_s:
        raise ValueError("splits.csv has no train or no val images: run split_data.py first")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = C.USE_AMP and device == "cuda"
    print(f"device: {device} | mixed precision: {use_amp} | train images: {len(train_s)} | val images: {len(val_s)}")

    model = smp.Unet(C.ENCODER, encoder_weights=C.ENCODER_WEIGHTS, classes=1).to(device)
    bce = torch.nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss("binary", from_logits=True)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, C.EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    train_set = Patches(train_s, C.PATCHES_PER_IMAGE)
    val_pairs = [load_pair_uint8(s) for s in val_s]
    ram = sum(a.nbytes + b.nbytes for a, b in train_set.sampler.pairs + val_pairs) / 1e9
    print(f"images + masks in RAM: {ram:.2f} GB (uint8)")
    loader = DataLoader(train_set, batch_size=C.BATCH_SIZE, shuffle=True, num_workers=C.NUM_WORKERS,
                        generator=torch.Generator().manual_seed(C.SEED), drop_last=True,
                        pin_memory=(device == "cuda"))

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    last_path, best_path = C.RESULTS_DIR / "last.pt", C.RESULTS_DIR / "best_unet.pt"
    start, best, log = 0, -1.0, []
    if last_path.exists():  # resume after a Colab disconnect
        ck = torch.load(last_path, map_location=device, weights_only=False)  # our own file
        if ck.get("epochs", C.EPOCHS) != C.EPOCHS:  # the learning-rate schedule was planned for that length
            raise SystemExit(f"{last_path} belongs to a {ck['epochs']}-epoch run but EPOCHS = {C.EPOCHS}. "
                             f"Set EPOCHS back to {ck['epochs']} to resume, or delete last.pt to start again.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, log = ck["epoch"], ck["best"], ck["log"]
        print(f"resumed after epoch {start} (best val IoU so far {best:.3f})")

    majority_target = MAJORITY_LEVEL / 255.0 + 1e-6  # same rule as metrics.majority
    for epoch in range(start, C.EPOCHS):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = bce(out, y) + dice(out, (y > majority_target).float())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        val_iou = validation_iou(model, val_pairs, device)
        log.append({"epoch": epoch + 1, "loss": total / max(len(loader), 1), "val_iou_pooled": val_iou})
        print(log[-1])
        if not np.isnan(val_iou) and val_iou > best:
            best = val_iou
            torch.save(model.state_dict(), best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "epochs": C.EPOCHS, "best": best,
                    "log": log}, last_path)
        pd.DataFrame(log).to_csv(C.RESULTS_DIR / "training_log.csv", index=False)
    if best < 0:
        raise RuntimeError("validation IoU was never computed: do the val masks contain any MA?")
    print(f"best validation IoU (pooled): {best:.3f}")


if __name__ == "__main__":
    main()
