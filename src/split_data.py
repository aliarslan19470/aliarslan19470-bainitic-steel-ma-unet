"""Step 2: split by SPECIMEN, never by image or tile.

Images from the same steel sample share preparation, etching and microstructure. If they
appear in both training and test sets, scores are inflated (data leakage).
If COL_TEMPERATURE is set, test and validation specimens are drawn inside each transformation
temperature, so both 400 and 500 C specimens are tested.
"""
import numpy as np
import pandas as pd

import config as C
from imageio_utils import stem_key


def check_metadata(meta):
    """Fail loudly on metadata that would make the split wrong."""
    cols = [C.COL_IMAGE, C.COL_SPECIMEN] + ([C.COL_TEMPERATURE] if C.COL_TEMPERATURE else [])
    for col in cols:
        if col not in meta.columns:
            raise KeyError(f"column '{col}' not in {C.METADATA_CSV.name}; columns are {list(meta.columns)}")
    if meta[C.COL_SPECIMEN].isna().any():
        raise ValueError(f"{int(meta[C.COL_SPECIMEN].isna().sum())} images have no specimen id")
    conflicts = meta.groupby("stem")[C.COL_SPECIMEN].nunique()
    if (conflicts > 1).any():
        raise ValueError(f"images listed under two specimens: {list(conflicts[conflicts > 1].index[:5])}")
    n_spec = meta[C.COL_SPECIMEN].nunique()
    if n_spec > C.MAX_SPECIMENS:
        raise ValueError(f"{n_spec} specimens found (dataset has 10): is COL_SPECIMEN an image-level id?")
    if C.COL_TEMPERATURE and (meta.groupby(C.COL_SPECIMEN)[C.COL_TEMPERATURE].nunique() > 1).any():
        raise ValueError("a specimen has more than one temperature")


def choose_specimens(specimens, rng):
    """Shuffle specimens and return (test set, val set)."""
    specimens = np.array(sorted(specimens))
    rng.shuffle(specimens)
    n = len(specimens)
    n_test = max(1, round(n * C.TEST_FRACTION))
    n_val = max(1, round(n * C.VAL_FRACTION))
    return set(specimens[:n_test]), set(specimens[n_test:n_test + n_val])


def make_split():
    meta = pd.read_csv(C.METADATA_CSV, dtype={C.COL_SPECIMEN: str})  # '01' must stay '01'
    if C.COL_IMAGE not in meta.columns:
        raise KeyError(f"column '{C.COL_IMAGE}' not in {C.METADATA_CSV.name}; columns are {list(meta.columns)}")
    meta["stem"] = meta[C.COL_IMAGE].map(stem_key)
    check_metadata(meta)
    meta = meta.drop_duplicates("stem")  # exact repeats only: conflicts were rejected above
    masks = {stem_key(p.name) for p in C.MASK_DIR.glob("*.png")}
    missing = masks - set(meta["stem"])
    if missing:
        print(f"WARNING: {len(missing)} masks have no metadata row and are left out")
    meta = meta[meta["stem"].isin(masks)].copy()
    meta[C.COL_SPECIMEN] = meta[C.COL_SPECIMEN].astype(str)
    if meta[C.COL_SPECIMEN].nunique() < 5:
        raise ValueError("fewer than 5 specimens: a specimen-level split is not meaningful")

    rng = np.random.default_rng(C.SEED)
    if C.COL_TEMPERATURE:
        groups = meta.groupby(C.COL_TEMPERATURE)[C.COL_SPECIMEN].unique()
    else:
        print("NOTE: COL_TEMPERATURE not set: the split is not stratified by temperature")
        groups = pd.Series({"all": meta[C.COL_SPECIMEN].unique()})
    test, val = set(), set()
    for specimens in groups:
        t, v = choose_specimens(specimens, rng)
        test |= t
        val |= v

    meta["split"] = meta[C.COL_SPECIMEN].map(lambda s: "test" if s in test else "val" if s in val else "train")
    temperature = next((c for c in (C.COL_TEMPERATURE, getattr(C, "COL_TEMPERATURE_REPORT", None))
                        if c and c in meta.columns), None)
    cols = ["stem", C.COL_SPECIMEN] + ([temperature] if temperature else []) + ["split"]
    meta[cols].to_csv(C.SPLIT_FILE, index=False)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta[cols].to_csv(C.RESULTS_DIR / "splits.csv", index=False)  # a copy that goes with the published results
    print(meta.groupby("split")[C.COL_SPECIMEN].agg(["nunique", "count"])
          .rename(columns={"nunique": "specimens", "count": "images"}))
    for name in ("test", "val"):
        print(f"{name} specimens: {sorted(test if name == 'test' else val)}")
    if temperature:
        print("images per split and temperature:")
        print(meta.groupby(["split", temperature]).size().unstack(fill_value=0))


if __name__ == "__main__":
    make_split()
