# Handover – BirchMice DeepFaune pipeline & annotator

Status: 18 December 2026. Written for whoever continues the project.

## 1. What this is

About 4.1 million Reconyx camera-trap images (2017–2024, ERDA) were run through **DeepFaune 1.5** to
**thin the data**:
- filter out empty sequences;
- identify the larger species;
- collect the small-mammal ("micromammal") detections as material for a future birch-mouse / micromammal
  classifier.

| part | where | what |
|---|---|---|
| batch pipeline | this repo (`run_pipeline.py`, `aggregate.py`, …) | detection + classification per image, sequences, EXIF, filter classes, final tables |
| annotator (GUI) | this repo, `reviewer/` + `Start Reviewer.bat` | check and correct the results sequence by sequence; run DeepFaune on a new folder; export CSV + COCO training annotations |
| R analysis | repo `birch_mice` | earlier data wrangling, EXIF extraction, training-data selection, validation plots |

Full documentation: `README.md` (pipeline) and `reviewer/README.md` (annotator, written for non-programmers).

## 2. Where things are (nothing of this is in git)

| what | location |
|---|---|
| images | ERDA, mounted on the PC as **Z:** with SSHFS-Win (`\\sshfs\<share-link-ID>@io.erda.au.dk!2222`) |
| file list (input) | `Z:\file_list_utf8.txt` (≈ 4.15 M paths, 290 MB) |
| species code table | `Z:\species_helper.csv` |
| results | **`Z:\DF_output\`** (≈ 6 GB): `final\` = tables per year, `per_folder\` = raw per-folder results + embeddings, `manifest\`, `logs\` |
| reviews made in the annotator | `Z:\DF_output\reviews\reviews.sqlite` (+ `custom_taxa.csv`) |
| DeepFaune code / weights | install yourself: DeepFaune 1.5 source code (https://www.deepfaune.cnrs.fr) and the DeepFaune 1.5 GUI, whose folder holds the `.pt` weights |
| ExifTool | install yourself: Windows build from https://exiftool.org |

Paths are set in `config.yaml` (shared template, in git). For your own computer, copy it to `config.local.yaml`
(not in git) and fill in the `EDIT` lines (DeepFaune, weights, ExifTool). It is used automatically when it exists.

**The ERDA share-link ID is the password.** Never write it into code, `config.yaml` or anything in git.
If it is needed in a script, keep it in a local, git-ignored file (e.g. `secrets.yaml`, already in `.gitignore`).
An older share link was once committed to `birch_mice`. It is revoked, and the code now uses `Z:/`.

## 3. Status of the DeepFaune run (18 Dec 2026)

| year | folders done / total | images done / total | state |
|---|---|---|---|
| 2017 | 40 / 40 | 100,502 / 100,502 | complete |
| 2018 | 143 / 143 | 651,978 / 651,978 | complete |
| 2019 | 118 / 118 | 326,273 / 326,273 | complete |
| 2020 | 68 / 68 | 204,338 / 204,338 | complete |
| 2021 | 147 / 147 | 89,418 / 89,418 | complete |
| 2023 | 259 / 489 | 1,101,870 / 1,777,436 | **≈ 676,000 images left, ≈ 62 h of running** |
| 2024 | 254 / 254 | 998,979 / 998,979 | complete |

The last run hung on 18 Dec at 04:03 in `Z:\2023\NOVANA\Fotos_SYD\Puglund_kamera50_OK\100RECNX`
(the Z: connection froze, see 5).

**To finish 2023:** the state of the run is in `Z:\DF_output` (copied on 18 Dec 2026). A folder counts as done
when `per_folder\<year>\<folder>\done.json` exists. Run with `output_dir` pointing at a copy of `Z:\DF_output`:
either directly at `Z:/DF_output`, or at a local copy (faster, and less load on the ERDA connection) that is
copied back to `Z:\DF_output` afterwards.
1. Close the hung Anaconda window. End any `python.exe` in Task Manager → Details.
2. Reconnect Z:. Check it with `dir "Z:\2023\NOVANA\Fotos_SYD\Puglund_kamera50_OK\100RECNX"`.
3. In the Anaconda Prompt:
   ```
   conda activate deepfaune-batch
   cd <your clone of>\birch_mouse_pipeline
   run_all_years.bat
   ```
   Finished folders are skipped. The run continues where it stopped and aggregates every year at the end.
   To save time, set the year line in `run_all_years.bat` to `for %%Y in (2023) do (`, then run
   `python aggregate.py --all` once at the end.
4. Check progress at any time (read-only): `python check_folders.py`. It is finished when 2023 shows
   **489 folders / 1,777,436 images** and `read_ok` ≈ `images`.
5. At the end, `final\` holds `sequences_<year>.csv`, `observations_<year>.csv`, `detections_<year>.parquet`,
   `micromammal_pool_<year>.csv`, `validation_labelled_<year>.csv`, plus the combined
   `sequences_all.csv` / `observations_all.csv`.

## 4. The annotator

- **Start:** double-click `Start Reviewer.bat` (environment `deepfaune-batch`, needs `flask`).
- **Datasets:** choose "Pipeline <year>" at the top.
- **Workflow:** sequences on the left, with traffic-light dots (red new · orange looked at · yellow unsaved ·
  green saved). Verdict keys 1–5, Enter saves.
- **Labels:** six linked taxonomy levels (`reviewer/taxonomy.csv`, own additions in `output/reviews/custom_taxa.csv`).
- **Export:** writes `output/exports/<dataset>_<date>/`:
  - `sequences.csv`, `boxes.csv`, `removed_boxes.csv`
  - `annotations_coco.json` (training data)
- **Second PC (reviewing only):** a light environment is enough:
  `pip install flask pandas pyarrow numpy pyyaml pillow`.
  Mount the ERDA share as Z:, then use `output_dir: 'Z:/DF_output'` (the template default), or a local copy of
  `Z:\DF_output\final` + `reviews` for speed. Keep `reviews.sqlite` in one place only, and copy it back to
  `Z:\DF_output\reviews` when done.
- **Not done yet:** drawing new boxes and moving or resizing boxes.

## 5. Known problems and their workarounds

| problem | symptom | what helps |
|---|---|---|
| **Z: (SSHFS to ERDA) freezes** | log stops after a `[folder] …` start line; window open; Ctrl+C does nothing | close the window or end `python.exe`, reconnect Z:, restart. The pipeline cannot detect a frozen read itself. A supervisor that does this automatically was discussed but not built. |
| Z: drops completely | `WARNING Drive … not reachable … Waiting up to 720 min` | reconnect Z:; the run continues by itself (`drive_wait_minutes` in `config.yaml`) |
| Windows restarts (updates) | log stops at night with no error, window gone | pause Windows Update / ask IT; then restart the run |
| folder rename refused ("Access is denied", virus scanner) | `could not rename … copying the files instead` | handled automatically since Nov 2026 |
| the ERDA link has max. 16 sessions | stalls when many programs use the same link | don't browse the same share link (browser, R, the annotator on another PC) during long runs; use a second share link for reviewing |

Diagnosis tools: `output\logs\run_pipeline.log`, `aggregate.log`, `python check_folders.py`
(`--reset-unreadable` redoes folders whose images could not be read).

## 6. Results so far (validation)

Images whose file names carry a manual species code (renamed copies; see `validation_labelled_<year>.csv`)
are compared with DeepFaune:
- **Image category correct:** about 88–94 %.
- **Sequence contains the expected category:** about 94–97 %.
- **Sequences kept by the filter (not "empty"):** about 99 %.

The exception is 2018: 269 labelled files there are non-camera images (maps, photos) without a capture time,
so its validation numbers are lower. Re-check them once 2018's final tables are rebuilt.

## 7. Ideas / next steps

- Micromammal classifier: the inputs are ready.
  - `micromammal_pool_<year>.csv`: every micromammal / undefined box, with path and box.
  - The 1024-d DINOv3 embeddings per box in `per_folder/<year>/<folder>/arrays.npz`.
  - Verified labels from the annotator's COCO export.
- Apply the annotator's main-label rule in `aggregate.py`: if DeepFaune's sequence average is "undefined" but
  a box is ≥ 0.8, use that species. It has not been done yet; it would rescue about 900 sequences per year
  from "undefined".
- Annotator: drawing and resizing boxes.
- More robust image access: read the images over ERDA HTTP (`anon.erda.au.dk/share_redirect/…`, with timeouts)
  instead of the SSHFS drive, or a supervisor script that restarts on hangs.

## 8. Repositories

- `kjgrethen/birch_mouse_pipeline`: this repo (pipeline + annotator).
- `kjgrethen/birch_mice`: R scripts (data wrangling, EXIF, training data, validation).
