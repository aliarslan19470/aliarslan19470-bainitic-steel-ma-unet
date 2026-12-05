"""Edit these settings after running `python src/inspect_data.py`.

The Aachen-Heerlen dataset (Iren et al., Sci. Data 8, 140, 2021) ships images plus CSV
annotation files. Column names below are placeholders: check them against the real files
and change them here, nowhere else.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"            # unzip the figshare download here
MASK_DIR = ROOT / "data" / "masks"         # created by make_masks.py
SPLIT_FILE = ROOT / "data" / "splits.csv"  # created by split_data.py
# On Colab, point this at Google Drive so a disconnect does not lose checkpoints:
#   import os; os.environ["MA_RESULTS_DIR"] = "/content/drive/MyDrive/ma_results"
RESULTS_DIR = Path(os.environ.get("MA_RESULTS_DIR", ROOT / "results"))

# --- annotation CSV (one row per polygon) ---------------------------------
POLYGON_CSV = RAW_DIR / "polygons.csv"   # CHANGE to the real file name
COL_IMAGE = "image_name"                 # column with the image file name
COL_POLYGON = "polygon"                  # WKT "POLYGON ((x y, ...))" or "[(x, y), ...]"
# How expert disagreement is stored. Set AT MOST ONE of these two, depending on the real CSV:
COL_AGREEMENT = None   # a column with the number of experts who drew this island (1..N_EXPERTS)
COL_EXPERT = None      # a column with the expert's id, if every expert's polygons are separate rows
# If both are None, every polygon counts as MA: the mask is the UNION of all experts (hard labels).
N_EXPERTS = 3
# Size (width, height) of the image the polygons were DRAWN on. The dataset paper says annotation
# images were displayed at 1024 x 768. If polygon coordinates use that size but the image files are
# larger, set POLY_COORD_SIZE = (1024, 768). None = coordinates are already in image pixels.
POLY_COORD_SIZE = None
# Images listed in the metadata but without any polygon get an all-zero mask (no MA), so the
# model is also scored on MA-free images. Set False only if such images were never annotated.
INCLUDE_IMAGES_WITHOUT_POLYGONS = True

# --- image metadata (one row per image) -----------------------------------
METADATA_CSV = RAW_DIR / "metadata.csv"  # CHANGE to the real file name
COL_SPECIMEN = "sample_id"               # specimen / steel sample identifier (used to split)
COL_TEMPERATURE = None                   # e.g. "temperature" (400 / 500 C): split is stratified by it
MAX_SPECIMENS = 20                       # the dataset has 10 specimens; more means a wrong column
IMAGE_DIR = RAW_DIR / "images"

# --- training ---------------------------------------------------------------
PATCH = 256          # training patch size in pixels
VAL_FRACTION = 0.2   # fraction of specimens for validation
TEST_FRACTION = 0.2  # fraction of specimens for testing
SEED = 42
ENCODER = "resnet34"           # change to a MicroNet encoder if you install those weights
ENCODER_WEIGHTS = "imagenet"
EPOCHS = 20
BATCH_SIZE = 8
PATCHES_PER_IMAGE = 16
LR = 1e-3
NUM_WORKERS = 2
USE_AMP = True       # mixed precision on the GPU: about 2x faster, same accuracy in practice
