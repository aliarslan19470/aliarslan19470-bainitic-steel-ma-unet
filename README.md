# MA-island segmentation in bainitic steel SEM images (baseline)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliarslan19470/bainitic-steel-ma-unet/blob/main/colab_run.ipynb)

**Author:** Arslan Ali. Code sample for my research proposal *"Quantifying Blocky Martensite–Austenite
Constituents in Laser-Cladded Nano-Bainitic Coatings from SEM Images"*: step 1, a baseline on public data.

## Summary
- **Question:** can a segmentation model find blocky martensite–austenite (MA) islands in SEM images of bainitic
  steel, on steels it has never seen?
- **Data:** public Aachen-Heerlen dataset: 1,705 SEM images (4000×) of 10 steels transformed at 400 or 500 °C,
  with MA islands outlined where at least 2 of 3 experts agreed.
- **Method:** U-Net (ResNet-34 encoder); soft labels from expert agreement; train / validation / test split
  **by steel**, so the test steels are completely unseen.
- **Result:** pooled MA IoU **0.43** on the 2 test steels (0.49 and 0.25), background IoU 0.94. The model finds
  most labelled MA but also marks islands the experts did not label (details and images below).
- **Scope:** the labels are MA islands, **not pure retained austenite**: SEM cannot separate austenite from fresh
  martensite inside an island, so this model measures MA constituents only.

![Steel 2 example](results/overlay_examples/steel2_img_01822_iou0.56.png)
*Unseen test steel 2. Left: SEM image. Right: model vs. expert labels (yellow = correct, red = false alarm,
green = missed). Image IoU 0.56.*

## Where to look in this repository
| To see | Open |
| --- | --- |
| All settings in one place (dataset files, columns, training parameters) | [`src/config.py`](src/config.py) |
| How expert polygons become soft-label masks | [`src/make_masks.py`](src/make_masks.py) |
| How the split by steel prevents data leakage | [`src/split_data.py`](src/split_data.py) |
| Training: loss, MA-centred patch sampling, checkpoint / resume | [`src/train.py`](src/train.py), [`src/patches.py`](src/patches.py) |
| Evaluation and metric definitions | [`src/evaluate.py`](src/evaluate.py), [`src/metrics.py`](src/metrics.py) |
| Full-image inference with overlapping tiles | [`src/inference.py`](src/inference.py) |
| Numbers behind every result below | [`results/`](results/) (`test_summary.json`, per steel, per image, training log) |
| More example images | [`results/overlay_examples/`](results/overlay_examples/) |
| Tests (data edge cases, metrics, leakage checks, end-to-end run) | [`tests/`](tests/) |
| Re-run everything in the browser (free GPU) | the **Open in Colab** button above |

## Data
- **Aachen-Heerlen annotated steel microstructure dataset** (Iren et al., *Sci. Data* 8, 140, 2021;
  figshare doi:10.6084/m9.figshare.c.5185004). **Licence: CC0** (public domain).
- 1,705 annotated SEM images (1024 × 768 px, 4000×), 10 steel types, transformed at 400 or 500 °C.
  The data is not stored in this repository; `download_data.sh` fetches it from figshare into `data/raw/`.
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
- **Pooled IoU (MA)**: the headline number: all intersections / all unions over the test pixels, so islands
  count by their area. Reported per steel and over all test steels.
- **Per-image IoU**: IoU of each image, then averaged; images with no MA in truth or prediction are undefined
  and left out of this average only. Given for comparison because it weights small islands more.
- **Background IoU**: the same for the non-MA class.
- **MA area fraction error**: |predicted − labelled MA area fraction| per steel: the quantity a materials study
  uses (see the limitation on label completeness below).

Pixel accuracy is not reported: background dominates and hides errors.

## Results (test steels, never seen in training)
One run: U-Net ResNet-34 (ImageNet weights), 20 epochs on a Colab T4 (about 80 min), seed 42.
Train: 6 steels / 1,195 images; validation: 2 steels / 297 images; test: steels **12** and **2** / 213 images.
All numbers come from `results/` (written by `src/evaluate.py`); package versions in `results/environment.txt`.

| Metric | Value |
| --- | --- |
| Test steels / images | 2 / 213 |
| Pooled IoU, MA (all test steels) | **0.43** (Dice 0.60) |
| Pooled IoU, MA, per steel: mean ± std (worst) | 0.37 ± 0.12 (worst 0.25, steel 12; steel 2: 0.49) |
| Per-image IoU, MA (mean) | 0.33 |
| Background IoU (pooled) | 0.94 |
| MA area fraction error (mean over steels) | 0.040 (steel 12: labelled 1.8 % vs predicted 3.8 %; steel 2: 10.7 % vs 16.7 %) |

Best validation IoU (pooled) was 0.43 at epoch 18, the same as on the test steels: no sign of overfitting to
the validation steels (`results/training_log.csv`).

**Reading the numbers** (computed from `results/test_per_image.csv`):
- The model finds most labelled MA (recall 0.62 on steel 12, 0.84 on steel 2) but also marks a lot of MA that
  is not labelled (precision 0.30 and 0.54). It predicts more MA than labelled in 87 % of the test images.
- In the overlay examples of steel 2, most false alarms (red) sit on bright blocky islands that look like the
  labelled ones but have no expert polygon: consistent with the label limitation below (islands that fewer than
  2 experts marked count as background). In steel 12 some false alarms follow smooth ridges and boundaries,
  which look like genuine model errors. This is a visual check of 4 images, not an expert re-annotation.
- Per image, predicted and labelled MA fractions are strongly correlated (r = 0.88): the model ranks images by
  MA content well, but over-estimates the amount.
- Two test steels only: the gap between steel 12 (0.25) and steel 2 (0.49) shows how much one split depends on
  which steels it holds; cross-validation (below) is needed before quoting a single number.

Steel 12 (the harder test steel), image IoU 0.27:
![Steel 12 example](results/overlay_examples/steel12_img_01193_iou0.27.png)

## Limitations and next steps
- **Labels are not exhaustive.** Only islands that at least 2 experts marked have polygons; islands that look
  similar but were marked by one expert or none count as background. The model can be "penalised" for finding
  real MA, so IoU measures agreement with the expert-selected islands, and the MA area fraction from the labels
  is a lower bound of the true MA content.
- Only 10 steel types: one test split holds 2 of them, so its score has a large uncertainty. Next step:
  steel-level 5-fold cross-validation, reporting mean ± std over folds.
- Labels are MA islands from conventional bainite (transformed at 400–500 °C); laser-cladded nano-bainite is much
  finer, so this model is a **starting point for transfer**, not a final tool. In the proposed project it would
  be fine-tuned on SEM images of laser-cladded coatings.

## How to run
- Full run on Google Colab (free T4 GPU): the **Open in Colab** button at the top
  (step-by-step notes in `COLAB_STEPS.md`).
- Locally: `bash download_data.sh`, then `python src/make_masks.py`, `src/check_masks.py`, `src/split_data.py`,
  `src/train.py`, `src/evaluate.py` (training needs a GPU).
- Tests (no GPU, no data needed): `pip install -r requirements.txt` (plus torch), then `pytest -v tests/`.
  `tests/test_smoke_train.py` runs the whole pipeline (masks → split → train → resume → evaluate) on a tiny
  fake dataset in the real dataset's file format, on the CPU.
