# BirchMice – DeepFaune batch pipeline (CPU)

> **Taking over the project?** Start with [`HANDOVER.md`](HANDOVER.md): status of the run, where the data lives,
> known problems. Related repository: [`birch_mice`](https://github.com/kjgrethen/birch_mice) (R analysis).

Runs DeepFaune 1.5 on the ~4.1 M Reconyx images listed in `file_list_utf8.txt`,
one folder at a time (resumable). The aims are to **filter out empty sequences**,
**identify the larger species**, and **collect the small-mammal detections** for a
future micromammal model. It keeps **all** bounding boxes, classifies **every**
animal box, combines the 5-image trigger sequences, and adds the EXIF / Reconyx
metadata.

**DeepFaune itself is not modified.** `df_multibox.py` reuses DeepFaune's own
detector setup (DF yolov8s + MegaDetector v1000 sorrel backstop, same
thresholds), its crop function and its classifier + bird head. It also uses the
weights of your GUI install. The difference is that it keeps every box, where
DeepFaune keeps only the best one.

## Camera-trap Annotator (GUI)
Double-click **`Start Reviewer.bat`**: run DeepFaune on any folder from the browser ("New project"),
check and correct the results sequence by sequence, and export results and training annotations.
See `reviewer/README.md`.

## Files
| file | what it does |
|---|---|
| `config.yaml` | all paths and settings (edit this first) |
| `build_manifest.py` | file list → `manifest/files.parquet`, `folders.csv` (jobs), `deployments.csv` |
| `run_pipeline.py` | per folder: ExifTool + detection (all boxes) + classification of each animal box |
| `aggregate.py` | labels, sequences, filter classes, MaxN counts, metadata join → final tables (no models, fast, re-runnable) |
| `df_multibox.py` | the DeepFaune extension (multi-box detection + per-box classification) |
| `exif_tools.py` | ExifTool wrapper, Reconyx maker notes → columns |
| `run_all_years.bat` | runs everything year by year |
| `check_folders.py` | health check of finished folders; `--reset-unreadable` to redo failed ones |

## One-time setup (Windows)
The GUI is a frozen app (its Python can't be reused), so the pipeline needs its
own environment. It uses the same library versions as the GUI.
```
conda create -n deepfaune-batch python=3.12
conda activate deepfaune-batch
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
`config.yaml` already points to your DeepFaune code folder, your GUI's weights
folder (`AppData/Local/Programs/DeepFaune`, read-only) and your ExifTool
(`Documents_C/exiftool-13.32_64/exiftool.exe`). Set `output_dir`.

## Running
```
python build_manifest.py                 # ~1-2 min
python run_pipeline.py --benchmark 200   # timing on your PC -> extrapolated days per year
python run_pipeline.py --year 2017       # smallest year first, check results
python aggregate.py --year 2017
```
- Re-running skips finished folders (`done.json`). Ctrl+C is safe: only the current folder is redone.
- To stop after the current folder, create an empty file `STOP` in `output_dir`. Delete it before restarting.
- Disable Windows sleep while it runs.
- **Drive Z: drops out:** a folder is only marked done when its images could be read. If more than 10 %
  (`max_unreadable_fraction`) fail, the folder is redone once; if the drive is gone, the run waits up to
  2 h (`drive_wait_minutes`) for it to come back and otherwise stops with an error. Start it again once the
  drive is back. Both settings are optional in `config.yaml`.
- **Check finished folders:** `python check_folders.py` shows per year how many images were really read
  (read-only). `python check_folders.py --reset-unreadable` marks folders that were mostly unreadable as
  not done (`done.json` → `done_unreadable.json`), so the next run redoes them; then re-run `aggregate.py`.
- After filling in `deployments.csv` (coordinates, `utc_offset_hours`) or changing
  thresholds (`classif_threshold`, `possible_animal_conf`), just re-run `aggregate.py`.

## Outputs (`output_dir/final/`)
- **`sequences_<year>.csv`**: one row per 5-image sequence, with the filter result `thin_class`:
  - `empty`: no box at all
  - `possible_animal`: no regular box, but a weak animal box ≥ `possible_animal_conf`
    (check these before discarding empties)
  - `micromammal`: only micromammal boxes
  - `other_animal`: at least one other confidently identified species (`other_species`
    lists them, e.g. `mustelid`, `bird passerine`, `cat`)
  - `undefined_animal`: animal boxes, but no class reaches `classif_threshold`
  - `human` / `vehicle`

  It also has DeepFaune's own sequence label (`seq_label`, `seq_score`),
  `maxn_animals`, `species_summary` (e.g. `micromammal (2); mustelid (1)`) and the
  metadata of the first image.
- **`observations_<year>.csv`**: one row per *sequence × species* with `maxn` (the
  maximum number of that species in any single image of the sequence), plus the
  date/time, temperature, moon phase, trigger mode, event number, camera
  serial/label, deployment, camera number and coordinates.
- `micromammal_pool_<year>.csv`: every animal box classified `micromammal` or
  `undefined`, with path and box coordinates. This is the candidate set for
  annotation and for training a small-mammal model.
- `detections_<year>.parquet`: every box, in pixels (`x1,y1,x2,y2`) and normalised (`bbox_x,bbox_y,bbox_w,bbox_h`).
  It holds `det_source` (DF/MDS), `above_threshold`, `species` (that box's own
  label), top-2 classes, and `species_final` (an `undefined` box takes a
  confident sequence label; flagged in `relabelled_by_sequence`).
- `images_<year>.parquet`: every image with all EXIF fields, box counts, `max_weak_animal_conf` and the image-level label.
- `validation_labelled_<year>.csv`: every image with a manual species in its file name. It has the
  expected DeepFaune category (from `species_helper.csv`), the image's own label, and its sequence
  (its own, or that of the original for duplicate copies). There are three flags:
  `image_category_correct`, `sequence_category_correct` and `kept_by_filter` (sequence not `empty`).
- Per folder (`per_folder/`): raw logits and **DINOv3 embeddings** for each animal
  box (`arrays.npz`). These are the input features for a future micromammal
  classifier. The full ExifTool dump is there too.

Reading the results in R:
```r
library(arrow); library(readr)
seqs <- read_csv("final/sequences_2023.csv")
obs  <- read_csv("final/observations_2023.csv")
dets <- read_parquet("final/detections_2023.parquet")
```

## Details worth knowing
- **Weak boxes:** detection runs down to `det_conf_floor` (0.2). Boxes below DeepFaune's
  thresholds (DF 0.6, MDS 0.5) are stored but not classified and not counted. The
  regular results are identical to DeepFaune's.
- **Sequences:** grouped by the Reconyx `Sequence` tag ("1 of 5" … "5 of 5") and
  `EventNumber`, with time gaps as a safety net and a fallback.
- **Renamed files:** any file not named `RCNX####.JPG` / `IMG_####.JPG` gets a `rename_status`:
  - `renamed_in_place`: no original of the same frame exists (as in 2017, 2021, 2023 and 2024). It *is* the
    original, so it stays in the sequences and counts, with its manual label.
  - `duplicate_copy`: the original with the same camera serial, time and sequence position also exists
    (as in 2018–2020). It is left out of sequences and counts and used only for validation.
  - `non_camera`: no EXIF capture time (maps, aerial photos). It is left out.

  Species codes are matched against `species_helper.csv` (case-insensitive). `X` / `SPG` mean uncertain,
  and `2x` / `x2` give the count. The table gives `manual_species`, `manual_latin`, `manual_common`, the
  expected DeepFaune category and `manual_uncertain`. Code-like tokens missing from the helper are
  listed in the log, so the helper can be extended.
- **Date/time:** taken from the EXIF `DateTimeOriginal`. On the HyperFire 2 sample,
  ExifTool decodes the Reconyx maker-note date with day and month swapped, and
  the maker-note weekday is wrong too, so those two are not used.
- **Timezone:** Reconyx stores none (EXIF `TimeZoneOffset` is always 0).
  `camera_datetime` is the raw camera clock and `timezone_status` says whether an
  offset was applied. Fill in `utc_offset_hours` per deployment in
  `deployments.csv` (or set `default_utc_offset_hours`).
- **Battery** is converted to volts (HyperFire 2 stores millivolts). The temperature is in °C.
