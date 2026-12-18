# Camera-trap Annotator

Run DeepFaune on a folder of camera-trap images, check and correct the results sequence by
sequence, and export a results table plus training annotations. Everything runs on your own
computer, in your web browser.

## Starting it
Double-click **`Start Reviewer.bat`** in the `birch_mouse_pipeline` folder. A black window opens
(leave it open while you work), then your browser shows the annotator. Close the black window to
stop. Tip: right-click `Start Reviewer.bat` → *Send to* → *Desktop (create shortcut)*.

The first time only (or after an update), install the extra package once in the Anaconda Prompt:
```
conda activate deepfaune-batch
pip install flask
```

## 1 · Run DeepFaune on a folder (“New project”)
1. Click **+ New project**, give it a name, and click **Browse…** to choose the image folder
   (sub-folders are included). The annotator shows how many images it found and roughly how long
   the run will take.
2. Click **Start DeepFaune**. A green bar at the top shows the progress. You can keep reviewing other
   data meanwhile, close the browser tab, or press **Stop**. **Continue** (under *Projects*) picks up where it stopped
   (the image folder that was running is redone).
3. When it is finished, click **Open results**. The project then appears in the *Dataset* list.

The settings (detector, thresholds, forbidden classes …) come from `config.yaml`; each project keeps
a copy in `output/projects/<name>/config.yaml`. Results of the large pipeline runs (`run_pipeline.py`)
appear in the *Dataset* list as “Pipeline <year>”.

## 2 · Check and correct
- **Left:** the sequences (one per camera trigger, usually 5 images). Filter by label (e.g. *possible
  animal*, *mustelid*), camera and review status; sort or draw a random sample.
  The dot in front of each sequence shows its status:
  🔴 not looked at yet · 🟠 looked at · 🟡 **changed but not saved** · 🟢 saved.
  Unsaved changes are kept (even if the browser is closed) until you save them or click *Discard changes*;
  the top bar shows “*n* not saved” – click it to jump to the first one.
  Under each sequence: the labels of its boxes and the images they are on, e.g.
  `badger (img 1, 2) · wild boar (img 4) · undefined (img 3, 5)`.
  *Min box conf* hides weak detections (0.4 works well).
- **Main label of a sequence:** DeepFaune's sequence label (class scores averaged over the best box of
  each image). If that is *undefined* but some boxes are confidently identified (≥ *2nd species ≥*,
  default 0.8), the species with confident boxes on the most images becomes the main label.
  A **second species** counts only if it has a confident box *and* is seen on at least 2 images or on
  the same image as the main species – a single odd frame (e.g. the back half of a badger leaving the
  picture, called “wild boar”) is shown in the image list but does not become a label.
- **Middle:** the images with the boxes. Click a thumbnail or use `←` `→`.
- **Sequence verdict:** `1` correct · `2` empty · `3` wrong label · `4` animal missed · `5` unsure,
  then `Enter` to save and go to the next sequence.
- **Labels** have six linked levels: *DeepFaune class › class › order › family › genus › species*.
  They are **prefilled** from DeepFaune (e.g. *fox* → … *Vulpes vulpes*; *mustelid* → … *Mustelidae*).
  Picking a lower level fills the upper ones; picking an upper level limits the lower lists. Leave a
  level open when you are unsure. **+ new taxon** adds a species that is not in the list yet.
- **Boxes:** click a box to relabel it. When you change a label (or delete a box), the annotator
  asks whether to do the same for the other boxes of that class in the sequence. **Apply to all boxes**
  (`A`) gives every box in the sequence the label at once; **Use for sequence** copies a box label to the
  sequence. Weak boxes can be marked as **Real animal**.
- **When you save a sequence**, these boxes are left out of the results: weak boxes you did not label or
  mark as real animal, and *undefined* boxes when another box of the sequence has an identified animal
  (*undefined animal* stays only when it is the only animal label of the sequence). They disappear from
  the image; tick *removed boxes* under the image to see them again, and give one a label to bring it back.

## 3 · Export
**Export** writes a folder `output/exports/<dataset>_<date>/` (the **Open folder** button opens it):
- `sequences.csv` – one row per sequence: DeepFaune result, your verdict, the final label (all
  taxonomy levels), count, notes. *label_source* says whether the label is yours or the model's;
  *final_box_labels* lists the labels of the kept boxes with MaxN (most boxes of that label on one image).
- `boxes.csv` – the boxes that count, with model label, final label and coordinates. Left out: deleted
  boxes, weak boxes of saved sequences that were not labelled or confirmed, and *undefined* boxes next to an
  identified animal (in a reviewed sequence an *undefined* box that is the only animal takes your sequence label).
- `removed_boxes.csv` – the boxes left out, with the reason (useful as negative examples for training).
- `annotations_coco.json` – training annotations (COCO format) from the sequences you reviewed:
  boxes in pixels with the full taxonomy; images reviewed as empty are included without boxes.

## Where things are stored
| what | where |
|---|---|
| your reviews | `output/reviews/reviews.sqlite` (never overwritten by DeepFaune runs) |
| new taxa you added | `output/reviews/custom_taxa.csv` |
| projects | `output/projects/<name>/` (results in `final/`, run log in `logs/project_run.log`) |
| exports | `output/exports/` |
| taxonomy list | `reviewer/taxonomy.csv` (edit to add or correct species) |

The images themselves are only read, never moved or changed.

## Keyboard
`←/→` image · `↑/↓` or `K/J` sequence · `1–5` verdict · `Enter` save & next · `A` apply box label to
all boxes · `W` weak boxes on/off · `Del` delete/restore box · `Esc` deselect · `?` help

## Still to come
Drawing new boxes and moving/resizing existing ones.

## Credits
The annotator's design and workflow follow **BatNet** by Gabriella Krivek et al. (Krivek et al. 2023,
*Remote Sensing in Ecology and Conservation*, https://doi.org/10.1002/rse2.339; https://github.com/GabiK-bat/BatNet).
It is a new implementation without BatNet code. The detections and labels come from **DeepFaune**
(Rigoudy et al. 2023, https://doi.org/10.1007/s10344-023-01742-7). See the main `README.md` for licences.
