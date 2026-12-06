# Run it on Google Colab (free GPU)

The quickest way: open **`colab_run.ipynb`** with the "Open in Colab" badge in the README, set
Runtime → Change runtime type → **T4 GPU**, and run the cells from top to bottom. Nothing needs to be
uploaded: the notebook downloads the dataset from figshare itself. `src/config.py` is already set for this
dataset. The steps below explain what each cell does.

1. **Google Drive.** Results (checkpoints, logs, metrics, overlays) go to `MyDrive/ma_results`, so a Colab
   disconnect loses nothing:
   ```
   from google.colab import drive; drive.mount('/content/drive')
   import os; os.environ["MA_RESULTS_DIR"] = "/content/drive/MyDrive/ma_results"
   ```
2. **Code, packages, tests** (torch is already installed on Colab):
   ```
   %cd /content
   !git clone https://github.com/aliarslan19470/aliarslan19470-bainitic-steel-ma-unet.git || git -C aliarslan19470-bainitic-steel-ma-unet pull
   %cd /content/aliarslan19470-bainitic-steel-ma-unet
   !pip install -q -r requirements.txt
   !python -m pytest -q tests/
   ```
3. **Dataset** (about 1.2 GB, 1–3 minutes; CC0 licence):
   ```
   !bash download_data.sh
   ```
4. **Masks, then look at them** before training:
   ```
   !python src/make_masks.py
   !python src/check_masks.py 3
   ```
   Expected: `masks written: 1705`, `polygons skipped: 0`, image size `1024x768`, no WARNING. The outlines in
   `MyDrive/ma_results/mask_check/` must sit on MA islands.
5. **Split, train, evaluate:**
   ```
   !python src/split_data.py
   !python src/train.py        # resumes from MyDrive/ma_results/last.pt if it exists
   !python src/evaluate.py
   !python src/morphology.py   # island size and shape, predicted vs. labelled
   !pip freeze > $MA_RESULTS_DIR/environment.txt
   ```
   Training: 20 epochs, about 1–2 hours on a T4 (estimate). **If Colab disconnects:** run steps 1–4 again
   (`make_masks.py` only, no need to look again), then `split_data.py` (same seed → same split) and
   `train.py`, which continues from the last finished epoch.
   If the pooled test IoU is above 0.9, do not report it yet: re-check step 4 and the split first.
6. **Publish the results.** From `MyDrive/ma_results/` download `training_log.csv`, `test_per_specimen.csv`,
   `test_summary.json`, `test_per_image.csv`, `test_per_temperature.csv`, `splits.csv`, `morphology*.csv`,
   `morphology.png` and `environment.txt` into the repository's `results/` folder on your computer, and 2–3 images from `overlays/` into `results/overlay_examples/`. Copy the numbers from `test_summary.json` into the README table. Then:
   ```
   git add results README.md
   git commit -m "Add test results"
   git push
   ```
   `data/` and `*.pt` (model weights) are never committed: they are in `.gitignore`.
