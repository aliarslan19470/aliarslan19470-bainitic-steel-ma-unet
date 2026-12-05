# MA-island segmentation in bainitic steel SEM images (baseline)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliarslan19470/bainitic-steel-ma-unet/blob/main/colab_run.ipynb)

Code sample for my research proposal *"Quantifying Blocky Martensite–Austenite Constituents in
Laser-Cladded Nano-Bainitic Coatings from SEM Images"* (step 1: baseline on public data).

**Author:** Arslan Ali

## What this does
Trains a U-Net to segment martensite–austenite (MA) islands in SEM images of bainitic steel, using the public
**Aachen-Heerlen annotated steel microstructure dataset** (Iren et al., *Sci. Data* 8, 140, 2021;
figshare doi:10.6084/m9.figshare.c.5185004).

**Important:** the labels mark **MA islands**, not pure retained austenite. SEM cannot separate austenite from
fresh martensite inside an island, so this model measures MA constituents only.

## Data
- 1,705 annotated SEM images (1024 × 768 px, 4000×), 10 steel types, transformed at 400 or 500 °C.
- **Licence: CC0** (public domain). The data is not stored in this repository; `download_data.sh` fetches it
  from figshare into `data/raw/`.
- How the labels were made (from the dataset's files): three experts each marked points on MA islands; a
  polygon was drawn only around islands marked by **at least 2 of the 3 experts**
  (8,909 polygons: 7,873 with 2 experts, 1,036 with all 3).

## Method
| Step | Script | What it does |
| --- | --- | --- |
| 0 | `src/inspect_data.py` | Lists the dataset files, columns and image sizes |
| 1 | `src/make_masks.py` | Expert polygons → soft masks (2/3 or 3/3 of experts); warns if polygons do not fit the images |
| 1b | `src/check_masks.py` | Saves mask outlines on a few images, to check alignment by eye before training |
| 2 | `src/split_data.py` | Train / validation / test split **by steel type** (6 / 2 / 2 types), so test steels are never seen in training |
| 3 | `src/train.py` | U-Net (ResNet-34 encoder), loss = BCE on soft labels + Dice on the majority label; half of the patches centred on MA; model chosen on validation steels only |
| 4 | `src/evaluate.py` | Metrics on the unseen test steels with tiled full-image inference, plus overlays |
| opt. | `src/predict_figure.py` | Qualitative check on a published SEM figure (no ground truth, no score) |

### Labels and expert disagreement
Each mask pixel stores the fraction of experts behind the island: 255 = all 3 experts, 170 = 2 of 3, 0 = no
polygon. Training uses this soft label in the BCE loss, so islands all experts agree on weigh more.
Ground truth for evaluation = pixels marked by **more than half** of the experts, i.e. every polygon.
Five steel types were transformed at both temperatures; splitting by type keeps both temperatures of a steel on
the same side of the split.

### Metrics (what the numbers mean)
- **Pooled IoU (MA)**: headline number: all intersections / all unions over the test pixels, so islands count
  by their area. Reported per steel and over all test steels.
- **Per-image IoU**: IoU of each image, then averaged; images with no MA in truth or prediction are undefined
  and left out of this average only. Given for comparison because it weights small islands more.
- **Background IoU**: the same for the non-MA class.
- **MA area fraction error**: |predicted − labelled MA area fraction| per steel: the quantity a materials study
  uses (see the limitation on label completeness below).
Pixel accuracy is not reported: background dominates and hides errors.

## Results (test steels, never seen in training)
Not yet run on the full dataset. This table will hold only numbers produced by `src/evaluate.py`
(`results/test_summary.json`).

| Metric | Value |
| --- | --- |
| Test steels / images | _not yet run_ |
| Pooled IoU, MA (all test steels) | _not yet run_ |
| Pooled IoU, MA, per steel: mean ± std (worst) | _not yet run_ |
| Per-image IoU, MA (mean) | _not yet run_ |
| Background IoU (pooled) | _not yet run_ |
| MA area fraction error (mean over steels) | _not yet run_ |

Overlay examples: `results/overlays/` (yellow = correct, red = false alarm, green = missed).

## Limitations and next steps
- **Labels are not exhaustive.** Only islands that at least 2 experts marked have polygons; islands that look
  similar but were marked by one expert or none count as background. The model can be "penalised" for finding
  real MA, so IoU measures agreement with the expert-selected islands, and the MA area fraction from the labels
  is a lower bound of the true MA content.
- Only 10 steel types: one test split holds 2 of them, so its score has a large uncertainty. Next step:
  steel-level 5-fold cross-validation, reporting mean ± std over folds.
- Labels are MA islands from conventional bainite (transformed at 400–500 °C); laser-cladded nano-bainite is much
  finer, so this model is a **starting point for transfer**, not a final tool.

## How to run
- Full run on Google Colab (free T4 GPU):
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliarslan19470/bainitic-steel-ma-unet/blob/main/colab_run.ipynb)
  (step-by-step notes in `COLAB_STEPS.md`).
- Locally: `bash download_data.sh`, then `python src/make_masks.py`, `src/check_masks.py`, `src/split_data.py`,
  `src/train.py`, `src/evaluate.py` (training needs a GPU).
- Tests (no GPU, no data needed): `pip install -r requirements.txt` (plus torch), then `pytest -v tests/`.
  `tests/test_smoke_train.py` runs the whole pipeline (masks → split → train → resume → evaluate) on a tiny
  fake dataset in the real dataset's file format, on the CPU.
