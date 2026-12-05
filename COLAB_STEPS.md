# Run it on Google Colab (free GPU)

The quickest way: open **`colab_run.ipynb`** with the "Open in Colab" badge in the README and run the cells
from top to bottom. The steps below explain what each cell does.

**Workflow in short:** edit code and `config.py` on your own computer → `git push` → in Colab `git pull` and run.
Results are written to Google Drive, so a Colab disconnect loses nothing. You never need to put a GitHub
password or token into Colab.

## Once
1. Download the dataset zip from figshare (doi:10.6084/m9.figshare.c.5185004) and upload it to Google Drive as
   `MyDrive/ma_data/dataset.zip`. Note the dataset's licence from the figshare page in the README.

## Every session
2. Open Colab → Runtime → Change runtime type → **T4 GPU**.
3. Mount Drive and choose where results go:
   ```
   from google.colab import drive; drive.mount('/content/drive')
   import os; os.environ["MA_RESULTS_DIR"] = "/content/drive/MyDrive/ma_results"
   ```
4. Get the latest code, install, test (torch is already installed on Colab):
   ```
   %cd /content
   !git clone https://github.com/aliarslan19470/bainitic-steel-ma-unet.git || git -C bainitic-steel-ma-unet pull
   %cd /content/bainitic-steel-ma-unet
   !pip install -q -r requirements.txt
   !python -m pytest -q tests/
   ```
5. Unzip the dataset from Drive (about a minute; needed again after every disconnect):
   ```
   !mkdir -p data/raw && unzip -q -n /content/drive/MyDrive/ma_data/dataset.zip -d data/raw
   ```

## First session only: set the configuration
6. Look at the files:
   ```
   !python src/inspect_data.py
   ```
   On your computer, set in `src/config.py`: file names, image / polygon / specimen columns, the image folder,
   how expert agreement is stored (`COL_AGREEMENT` or `COL_EXPERT`, or neither), the temperature column if
   there is one, and `POLY_COORD_SIZE` if the polygons were drawn on 1024 × 768 images. Commit, push, then in
   Colab: `!git pull`.

## Run the pipeline
7. Make the masks and **look at them** before training:
   ```
   !python src/make_masks.py
   !python src/check_masks.py 3
   ```
   Open `MyDrive/ma_results/mask_check/*.png`: the outlines must sit on the MA islands. If make_masks prints a
   WARNING about polygons not fitting the images, fix `POLY_COORD_SIZE` and repeat this step.
8. Split, train, evaluate:
   ```
   !python src/split_data.py
   !python src/train.py        # resumes from MyDrive/ma_results/last.pt if it exists
   !python src/evaluate.py
   !pip freeze > $MA_RESULTS_DIR/environment.txt
   ```
   **If Colab disconnects:** run steps 2–5 again, then `make_masks.py`, `split_data.py` (same seed → same split)
   and `train.py`, which continues from the last finished epoch.
   If the pooled test IoU is above 0.9, do not report it yet: re-check step 7 and the split first.

## Publish the results
9. From `MyDrive/ma_results/` download `training_log.csv`, `test_per_specimen.csv`, `test_summary.json`,
   `environment.txt` and 2–3 images from `overlays/` into the repository's `results/` folder on your computer.
   Copy the numbers from `test_summary.json` into the README table. Then:
   ```
   git add results README.md
   git commit -m "Add test results"
   git push
   ```
   `data/` and `*.pt` (model weights) are never committed: they are in `.gitignore`.
