# Measuring blocky martensite–austenite (MA) in bainitic steel from SEM images

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliarslan19470/aliarslan19470-bainitic-steel-ma-unet/blob/main/colab_run.ipynb)

**Arslan Ali** · Code sample for the research proposal *"Quantifying Blocky Martensite–Austenite Constituents in
Laser-Cladded Nano-Bainitic Coatings from SEM Images"* (proposed for Prof. Yanbing Guo, Shanghai Maritime
University). This repository is **Step 1** of that proposal: a complete, tested baseline on public data that
needs no lab images.

## In one minute
- **Materials problem.** In laser-cladded nano-bainitic coatings, blocky retained austenite at interdendritic
  regions is less stable than film austenite and can transform to martensite, yet its amount and morphology are
  still judged by eye from SEM images.
- **What this repository does.** It trains a segmentation model that marks MA islands in SEM images, and then
  *measures* them: area fraction, island size and island shape, on steels the model has never seen.
- **Result on 2 unseen test steels (213 images).** MA IoU **0.43** (0.49 and 0.25 per steel), background
  IoU 0.94. Island **shape** matches the experts' (median aspect ratio 1.90 vs 1.90 and 2.04 vs 1.96) and
  **size** is within about 10 %, but the model marks 1.6–2.4 times as many islands as were labelled, so it
  over-estimates the MA fraction.
- **Why it matters for the proposal.** The same pipeline, fine-tuned on the group's images (Step 2), turns
  "blocky fraction estimated" into "blocky MA measured, per specimen, with an error bar" (Step 3).
- **Scope, stated up front.** SEM cannot separate retained austenite from fresh martensite inside an island,
  so the image target is **MA, not pure retained austenite**; the austenite share must come from XRD or EBSD.

![Unseen test steel 2: SEM image and model vs. expert labels](results/overlay_examples/steel2_img_01822_iou0.56.png)
*Unseen test steel 2. Left: SEM image. Right: model vs. expert labels: yellow = correct, red = marked by the
model but not labelled, green = labelled but missed. Image IoU 0.56.*

## 1. The materials problem
In laser-cladded nano-bainitic coatings, blocky retained austenite (RA) forms at interdendritic regions. It has
a lower carbon content than film or island RA, is therefore less stable, and can transform to martensite
(Guo et al. 2020). Its share rises sharply with the isothermal temperature:

| Isothermal treatment | Total RA, XRD (vol.%) | Blocky RA, estimated (vol.%) | RA carbon (at.%) |
| --- | --- | --- | --- |
| 200 °C, 24 h | 17 | 5 | 6.2 |
| 250 °C, 16 h | 24 | 9 | 5.5 |
| 300 °C, 8 h | 38 | 24 | 4.7 |

*Guo et al. (2020), as reported in the proposal: total RA by X-ray diffraction; blocky RA estimated by the
authors.*

The total comes from XRD, but the **blocky share is an estimate**: blocky morphology is still judged
qualitatively from SEM images. Measuring it needs a method that finds each blocky constituent in an SEM image and
reports its fraction, size, shape and location, image by image.

**What an image can and cannot tell.** In SEM, a blocky island of retained austenite and an island that has
partly transformed to fresh martensite look alike. The measurable image target is therefore the blocky
**martensite–austenite (MA) constituent**; the austenite fraction inside it comes from XRD and, where available,
EBSD.

## 2. Before and after
| | Today (qualitative) | With this pipeline |
| --- | --- | --- |
| Where is blocky MA? | judged by eye on selected images | pixel map for every image |
| How much? | estimated blocky fraction | measured MA area fraction per image and per specimen |
| What size and shape? | described in words | distributions of island size and aspect ratio |
| How reliable? | not quantified | scores on specimens the model never saw, per specimen |
| Can someone repeat it? | depends on the observer | same code, same numbers: one click on Colab |

## 3. Where this repository fits in the proposal
```mermaid
flowchart LR
    A["<b>Step 1 · this repository</b><br/>Public Aachen-Heerlen SEM data<br/>baseline model + MA measurement"] --> B["<b>Step 2 · transfer</b><br/>test on the group's laser-cladded SEM images<br/>fine-tune with a small agreed label set<br/>checked by a metallurgist, EBSD-informed"]
    B --> C["<b>Step 3 · measurement</b><br/>blocky MA fraction, size, shape<br/>across 200 / 250 / 300 °C<br/>compared with the published blocky estimates"]
```

| Promise in the proposal (Step 1) | Status in this repository |
| --- | --- |
| Train on the public Aachen-Heerlen dataset (1,705 images, expert-labelled MA islands) | ✓ all 1,705 images, 8,909 expert polygons |
| Split by specimen | ✓ split by steel: the 2 test steels never appear in training or model selection |
| Keep expert disagreement as soft labels | ✓ 2 of 3 experts → 0.67, 3 of 3 → 1.0 in the training loss |
| Report per-class scores | ✓ IoU for MA and for background, per steel |
| Image target is MA, not retained austenite | ✓ stated in the code and in every result |
| Measure fraction, size and shape | ✓ area fraction, island size and aspect ratio, model vs. experts (§6) |
| Success target: IoU ≥ 0.6 on held-out specimens | defined for Step 2 (the group's specimens after fine-tuning). This public baseline reaches 0.43; §7 explains the gap and what Step 2 changes |

## 4. Data
- **Aachen-Heerlen annotated steel microstructure dataset** (Iren et al., *Sci. Data* 8, 140, 2021;
  figshare doi:10.6084/m9.figshare.c.5185004). **Licence: CC0** (public domain).
- 1,705 annotated SEM images (1024 × 768 px, 4000×) of 10 steels, transformed at 400 or 500 °C. Five steels
  were transformed at both temperatures.
- How the labels were made (from the dataset's files): three experts each marked points on MA islands; a
  polygon was drawn only around islands marked by **at least 2 of the 3 experts**
  (8,909 polygons: 7,873 with 2 experts, 1,036 with all 3).
- The data is not stored here; `download_data.sh` fetches it from figshare.

## 5. Method
```mermaid
flowchart LR
    P["Expert polygons<br/>+ agreement (2/3, 3/3)"] --> M["Soft masks<br/>make_masks.py"]
    I["1,705 SEM images"] --> M
    M --> S["Split by steel<br/>6 train / 2 val / 2 test<br/>split_data.py"]
    S --> T["U-Net, ResNet-34 encoder<br/>train.py"]
    T --> E["Full-image prediction<br/>overlapping tiles<br/>evaluate.py"]
    E --> R["IoU per class and steel<br/>MA area fraction<br/>island size and shape<br/>morphology.py"]
```

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `src/make_masks.py` | Expert polygons → soft masks: 255 = all 3 experts, 170 = 2 of 3; warns if polygons do not fit the images |
| 1b | `src/check_masks.py` | Draws mask outlines on images, to check alignment by eye before training |
| 2 | `src/split_data.py` | Split **by steel** (6 / 2 / 2), so test steels are never seen in training or model selection |
| 3 | `src/train.py` | Loss = BCE on soft labels + Dice on the majority label; half of the training patches centred on MA (MA covers only ~7 % of the pixels); best model chosen on the validation steels |
| 4 | `src/evaluate.py` | Prediction on full images with overlapping tiles; IoU, Dice, MA area fraction per image and per steel; overlays |
| 5 | `src/morphology.py` | Size and shape of every MA island, model vs. experts |
| opt. | `src/predict_figure.py` | Qualitative overlay on a published SEM figure (no ground truth, so no score) |

**Metrics.** *Pooled IoU* (headline): all intersections / all unions over the test pixels, so islands count by
their area. *Per-image IoU*: averaged over images, gives small islands more weight. *Background IoU*: the
non-MA class. *MA area fraction error*: |predicted − labelled| per steel. Pixel accuracy is not reported:
background dominates and hides errors.

## 6. Results (test steels 12 and 2, never seen in training)
One run: 20 epochs on a Colab T4 (about 80 min), seed 42. Every number below is in [`results/`](results/);
the exact split of every image is in [`results/splits.csv`](results/splits.csv); package versions in
`results/environment.txt`.

| Split | Steels | Images at 400 °C | Images at 500 °C |
| --- | --- | --- | --- |
| Train | 1, 10, 11, CFB2, 8, 03 | 630 | 565 |
| Validation (model selection) | 01, 5 | 0 | 297 |
| Test (never seen) | 12, 2 | 175 | 38 |

### Segmentation
| Metric | Value |
| --- | --- |
| Pooled IoU, MA (both test steels) | **0.43** (Dice 0.60) |
| Pooled IoU, MA, per steel | steel 2: 0.49 · steel 12: 0.25 (mean 0.37 ± 0.12) |
| Per-image IoU, MA (mean) | 0.33 |
| Background IoU (pooled) | 0.94 |
| Recall / precision, MA | steel 2: 0.84 / 0.54 · steel 12: 0.62 / 0.30 |

The best validation IoU (0.43, epoch 18) equals the test IoU: no sign of overfitting to the validation steels
(`results/training_log.csv`).

### Per transformation temperature
The proposal's success rule is set per temperature, so the test scores are also split by temperature
([`results/test_per_temperature.csv`](results/test_per_temperature.csv)):

| Test images | Images | Pooled IoU, MA | MA fraction: labelled → predicted |
| --- | --- | --- | --- |
| all test steels, 400 °C | 175 | 0.44 | 6.3 % → 10.3 % |
| all test steels, 500 °C | 38 | 0.25 | 1.5 % → 3.4 % |
| steel 12 at 400 °C | 88 | 0.25 | 2.0 % → 4.0 % |
| steel 12 at 500 °C | 38 | 0.25 | 1.5 % → 3.4 % |
| steel 2 at 400 °C | 87 | 0.49 | 10.7 % → 16.7 % |

The 500 °C test images all come from one steel (12), and within that steel 400 °C and 500 °C score the same.
So the gap between the temperature rows reflects the steel, not the temperature: this split cannot separate
the two. The validation steels (01 and 5) were all transformed at 500 °C, so the model was selected on 500 °C
images only. A temperature effect needs a split with several held-out steels at each temperature (§8).

### Measurement: fraction, size and shape
Every MA island (connected region, at least 20 px) was measured in the model's prediction and in the expert
labels of all 213 test images (`src/morphology.py`; the same predictions reproduce the pooled IoU of 0.4294).
Sizes are in pixels (4000×, 1024 × 768 px images).

| Test steel | Source | MA area fraction | Islands per image | … of at least the smallest labelled size | Median diameter (px) | Median aspect ratio | Median solidity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | experts | 1.8 % | 2.4 | 2.4 | 77 | 1.90 | 0.85 |
| 12 | model | 3.8 % | 7.7 | 5.9 | 60 (69 ≥ 28 px) | 1.84 (1.90 ≥ 28 px) | 0.91 |
| 2 | experts | 10.7 % | 6.5 | 6.5 | 108 | 1.96 | 0.80 |
| 2 | model | 16.7 % | 14.0 | 10.6 | 80 (98 ≥ 37 px) | 1.96 (2.04 ≥ 37 px) | 0.86 |

![Island size and shape, model vs. experts](results/morphology.png)
*Distributions of island size (top) and aspect ratio (bottom) on the two unseen test steels. Blue: expert
labels; orange: model. Files: `results/morphology_summary.csv`, `results/morphology_islands.csv`.*

- **Shape is reproduced.** In the size range the experts labelled, the median aspect ratio of the model's
  islands matches the experts' (1.90 vs 1.90 on steel 12, 2.04 vs 1.96 on steel 2), and the distributions have
  the same form (lower panels).
- **Size is close.** Median diameters are within about 10 % of the labelled islands in that range
  (69 vs 77 px and 98 vs 108 px). The model's islands are slightly more compact (higher solidity): its outlines
  are smoother than hand-drawn polygons.
- **Count and fraction are too high.** No labelled island is smaller than 28 px (steel 12) or 37 px (steel 2)
  across. A quarter of the model's islands are smaller than that, but they add only about 1 % of its MA area.
  The over-estimated fraction comes from extra islands of normal size: 1.6–2.4 times as many per image as
  labelled, the bright blocky regions seen in red in the examples.

### Example: the harder test steel
![Unseen test steel 12: SEM image and model vs. expert labels](results/overlay_examples/steel12_img_01193_iou0.27.png)
*Steel 12 has little MA (1.8 % of the area in the labels). Some red areas follow smooth ridges and boundaries:
genuine model errors. Image IoU 0.27. More examples in [`results/overlay_examples/`](results/overlay_examples/).*

## 7. What the baseline teaches for the laser-cladded coatings
- **The labels, not only the model, limit the score.** Only islands marked by at least 2 of 3 experts have
  polygons. In the steel 2 examples most red areas sit on bright blocky islands that look like the labelled
  ones but have no polygon (a visual check of 4 images, not a re-annotation). A score against incomplete labels
  understates the model, and the labelled MA fraction is a lower bound. This is why Step 2 uses a **small,
  agreed label set checked by a metallurgist**, labelled completely on each image.
- **One split is not one number.** The two test steels score 0.49 and 0.25. On the group's material, results
  must be reported **per held-out specimen and per temperature**, as the proposal's success rule requires.
- **Shape transfers more easily than amount.** Island shape and size already agree with the experts, and per
  image the predicted and labelled MA fractions correlate strongly (r = 0.88), but the model finds more islands
  than were labelled and so over-estimates the fraction. Comparing with the published blocky estimates (Step 3)
  needs this bias calibrated on completely labelled images of the coatings first.
- **Transfer is a real test, not a formality.** The public steels were transformed at 400–500 °C; the coatings
  at 200–300 °C have a much finer structure. The stop rule in the proposal (report a measured transfer failure if
  the target is not met) is the honest answer if the baseline does not carry over.

## 8. Limitations and next steps
- Labels cover only islands that at least 2 experts marked (see §7).
- 10 steels only: next, steel-level 5-fold cross-validation, reporting mean ± std over folds, with each
  temperature represented among the held-out steels.
- Two of the six training steels contribute very few images (steel 03: 3, steel 8: 13), so the model learned
  mainly from four steels.
- Sizes are in pixels: the dataset gives the magnification (4000×) but not the pixel size; µm need the
  microscope calibration.
- Blocky vs. film is not separated yet: the aspect-ratio distribution is measured, but a threshold should be
  agreed with metallurgists, not invented.

## Repository guide
| To see | Open |
| --- | --- |
| All settings (dataset files, columns, training parameters) | [`src/config.py`](src/config.py) |
| Expert polygons → soft-label masks | [`src/make_masks.py`](src/make_masks.py) |
| Split by steel (no data leakage) | [`src/split_data.py`](src/split_data.py) |
| Training: loss, MA-centred patches, checkpoint and resume | [`src/train.py`](src/train.py), [`src/patches.py`](src/patches.py) |
| Evaluation and metric definitions | [`src/evaluate.py`](src/evaluate.py), [`src/metrics.py`](src/metrics.py) |
| Island size and shape | [`src/morphology.py`](src/morphology.py) |
| Full-image prediction with overlapping tiles | [`src/inference.py`](src/inference.py) |
| All result files | [`results/`](results/) |
| Tests: data edge cases, metrics, leakage checks, end-to-end run | [`tests/`](tests/) |

## How to run
- **In the browser (free GPU):** the *Open in Colab* button at the top runs everything: download, masks,
  training, evaluation, measurement (step-by-step notes in `COLAB_STEPS.md`).
- **Locally:** `bash download_data.sh`, then `python src/make_masks.py`, `src/split_data.py`, `src/train.py`,
  `src/evaluate.py`, `src/morphology.py` (training needs a GPU).
- **Tests** (no GPU, no data): `pip install -r requirements.txt` (plus torch), then `pytest -v tests/`. One test
  runs the whole pipeline on a tiny fake dataset in the real dataset's file format.
- **Reproducibility:** fixed seed (42), the split of every image in `results/splits.csv`, exact package
  versions in `results/environment.txt`. Re-running the evaluation with the saved model on a CPU gave the same
  scores to 4 decimals (pooled IoU 0.4294; GPU and CPU rounding differ on 0.003 % of the pixels).

## References
- Guo et al., *Materials* 13 (2020) 3017.
- Guo et al., *Materials* 10 (2017) 800.
- Shen et al., *J. Mater. Sci. Technol.* 93 (2021) 191–204.
- Durmaz et al., *Nat. Commun.* 12 (2021) 6272.
- Iren et al., *Sci. Data* 8 (2021) 140; dataset doi:10.6084/m9.figshare.c.5185004.
