"""All settings in one place.

File and column names match the Aachen-Heerlen dataset (Iren et al., Sci. Data 8, 140, 2021;
figshare doi:10.6084/m9.figshare.c.5185004), checked against the real CSV files.
For another dataset, run `python src/inspect_data.py` and change them here, nowhere else.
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

# Files of the Aachen-Heerlen dataset on figshare (downloaded by download_data.sh).
#
# How the experts worked (checked on the real CSV files):
# 3 experts each marked points on MA islands. A polygon was drawn only around points marked by at
# least 2 of the 3 experts; the points-of-interest (POI) file lists, per image, the points with
# double and triple agreement. Polygon coordinates are in 1024 x 768 pixels.

# --- annotation CSV (one row per polygon) ---------------------------------
POLYGON_CSV = RAW_DIR / "nature_scidata_heerlen_aachen_steel_annotations_polygon.csv"
CSV_SEP = ";"                            # the dataset's annotation CSVs use semicolons
COL_IMAGE = "image_url"                  # column with the image file name
COL_POLYGON = "polygon"                  # "[(x, y), ...]" (WKT "POLYGON ((x y, ...))" also works)
# How expert agreement is stored. Use ONE of these three sources, depending on the dataset:
COL_AGREEMENT = None   # a column with the number of experts who drew this island (1..N_EXPERTS)
COL_EXPERT = None      # a column with the expert's id, if every expert's polygons are separate rows
POI_CSV = RAW_DIR / "nature_scidata_heerlen_aachen_steel_annotations_POI.csv"  # this dataset
COL_POINT = "point"                      # polygon CSV: the point the polygon was drawn around
POI_AGREEMENT_COLS = {3: "tripleAgreement", 2: "doubleAgreement"}  # POI CSV: experts -> column
# If all three are None, every polygon counts as MA: the mask is the UNION of all experts (hard labels).
N_EXPERTS = 3
# Size (width, height) of the image the polygons were DRAWN on. If the image files are larger than
# the annotation coordinates, set POLY_COORD_SIZE = (1024, 768). None = coordinates are image pixels.
POLY_COORD_SIZE = None
# Annotated images without any polygon get an all-zero mask (no MA), so the model is also scored
# on MA-free images. "Annotated" = listed in POI_CSV (images the experts looked at); images that
# were never annotated get no mask and are left out.
INCLUDE_IMAGES_WITHOUT_POLYGONS = True

# --- image metadata (one row per image) -----------------------------------
METADATA_CSV = RAW_DIR / "nature_scidata_steel_metadata.csv"
COL_SPECIMEN = "type"                    # steel sample (10 values; read as text: "01" is not "1")
# Five steels were transformed at both 400 and 500 C, so splitting by steel keeps BOTH temperatures
# of a steel on the same side. That makes stratifying by temperature impossible: keep this None.
COL_TEMPERATURE = None
# Not used for splitting: copied into splits.csv so the test scores are also reported per temperature.
COL_TEMPERATURE_REPORT = "temperature"
MAX_SPECIMENS = 20                       # the dataset has 10 steels; more means a wrong column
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
