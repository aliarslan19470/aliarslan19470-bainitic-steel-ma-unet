# MA-island segmentation in bainitic steel SEM images (baseline)

Code sample for my research proposal *"Quantifying Blocky Martensite–Austenite Constituents in
Laser-Cladded Nano-Bainitic Coatings from SEM Images"* (step 1: baseline on public data).

**Author:** Arslan Ali

## What this does
Trains a U-Net to segment martensite–austenite (MA) islands in SEM images of bainitic steel, using the public
**Aachen-Heerlen annotated steel microstructure dataset** (Iren et al., *Sci. Data* 8, 140, 2021;
figshare doi:10.6084/m9.figshare.c.5185004).

**Important:** the labels mark **MA islands**, not pure retained austenite. SEM cannot separate austenite from
fresh martensite inside an island, so this model measures MA constituents only.

**Dataset licence:** to be confirmed (see the figshare page). The data is not included in this repository.

## Method
| Step | Script | What it does |
| --- | --- | --- |
| 0 | `src/inspect_data.py` | Lists the dataset files, columns and image sizes |
| 1 | `src/make_masks.py` | Expert polygons → masks; images without MA get empty masks; warns if polygons do not fit the images |
| 1b | `src/check_masks.py` | Saves mask outlines on a few images, to check alignment by eye before training |
| 2 | `src/split_data.py` | Train / validation / test split **by specimen** (optionally stratified by transformation temperature) |
| 3 | `src/train.py` | U-Net (ResNet-34 encoder), loss = BCE on soft labels + Dice on the majority label; half of the patches centred on MA; model chosen on validation specimens only |
| 4 | `src/evaluate.py` | Metrics on unseen test specimens with tiled full-image inference, plus overlays |
| opt. | `src/predict_figure.py` | Qualitative check on a published SEM figure (no ground truth, no score) |

### Labels and expert disagreement
Each mask pixel stores the fraction of experts who marked it as MA (0–255). This is a soft label **only if the
dataset provides expert agreement** (a count per polygon, or one row per expert); `make_masks.py` supports both.
If it provides neither, the mask is the union of all polygons and the labels are hard. Which case applies is set
in `src/config.py` after inspecting the data. Ground truth for evaluation = pixels marked by **more than half**
of the experts.

### Metrics (what the numbers mean)
- **Pooled IoU (MA)** — headline number: all intersections / all unions over the test pixels, so islands count
  by their area. Reported per specimen and over all test specimens.
- **Per-image IoU** — IoU of each image, then averaged; images with no MA in truth or prediction are undefined
  and left out of this average only. Given for comparison because it weights small islands more.
- **Background IoU** — the same for the non-MA class.
- **MA area fraction error** — |predicted − true MA area fraction| per specimen: the quantity a materials study
  actually uses.
Pixel accuracy is not reported: background dominates and hides errors.

## Results (test specimens, never seen in training)
Not yet run on the full dataset. This table will hold only numbers produced by `src/evaluate.py`
(`results/test_summary.json`).

| Metric | Value |
| --- | --- |
| Test specimens / images | _not yet run_ |
| Pooled IoU, MA (all test specimens) | _not yet run_ |
| Pooled IoU, MA, per specimen: mean ± std (worst) | _not yet run_ |
| Per-image IoU, MA (mean) | _not yet run_ |
| Background IoU (pooled) | _not yet run_ |
| MA area fraction error (mean over specimens) | _not yet run_ |

Overlay examples: `results/overlays/` (yellow = correct, red = false alarm, green = missed).

## Limitations and next steps
- The dataset has only 10 specimens, so one test split holds about 2 of them and its score has a large
  uncertainty. Next step: specimen-level 5-fold cross-validation, reporting mean ± std over folds.
- Labels are MA islands from conventional bainite (transformed at 400–500 °C); laser-cladded nano-bainite is much
  finer, so this model is a **starting point for transfer**, not a final tool.
- The achievable IoU is limited by how much the experts themselves disagree.

## How to run
- Tests (no GPU, no data needed): `pip install -r requirements.txt` (plus torch), then `pytest -v tests/`.
  `tests/test_smoke_train.py` runs the whole pipeline (masks → split → train → resume → evaluate) on a tiny
  fake dataset on the CPU.
- Full run on Google Colab (free T4 GPU):
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliarslan19470/bainitic-steel-ma-unet/blob/main/colab_run.ipynb)
  — step-by-step notes in `COLAB_STEPS.md`.
