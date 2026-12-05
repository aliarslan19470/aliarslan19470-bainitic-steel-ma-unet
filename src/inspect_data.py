"""Step 0: look at the downloaded dataset before writing any model code.

Prints every CSV file with its columns and first rows, counts images by type and shows
the image sizes. Use the output to set the column names in config.py.
"""
from collections import Counter

import pandas as pd
from PIL import Image

from config import RAW_DIR
from imageio_utils import IMAGE_SUFFIXES


def main():
    csvs = sorted(RAW_DIR.rglob("*.csv"))
    print(f"Found {len(csvs)} CSV files under {RAW_DIR}\n")
    for f in csvs:
        try:
            df = pd.read_csv(f, nrows=5, sep=None, engine="python")  # detects ',' or ';'
            print(f"== {f.relative_to(RAW_DIR)} ==")
            print("columns:", list(df.columns))
            print(df.head(3).to_string(), "\n")
        except Exception as e:  # noqa: BLE001  (show unreadable files, keep going)
            print(f"!! could not read {f}: {e}\n")
    images = [p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    print("images by type:", dict(Counter(p.suffix.lower() for p in images)))
    sizes = Counter((Image.open(p).size, Image.open(p).mode) for p in images[:200])
    print("sizes and modes of the first 200 images ((width, height), mode): count")
    for (size, mode), n in sizes.most_common():
        print(f"  {size} {mode}: {n}")


if __name__ == "__main__":
    main()
