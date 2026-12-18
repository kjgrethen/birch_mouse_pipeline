"""Step 2 - run detection + classification + EXIF, one folder (= one job) at a time.

Results per folder go to <output_dir>/per_folder/<year>/<folder_id>/ :
  images.parquet      one row per image: EXIF/Reconyx metadata + detection counts
  detections.parquet  one row per box (animal / person / vehicle) with coordinates
  arrays.npz          raw classifier logits (+ bird logits, embeddings) per animal box
  exif_full.json.gz   complete ExifTool dump (optional)
  done.json           written last; a folder with done.json is skipped on re-runs

Usage examples:
  python run_pipeline.py --benchmark 200            # timing test, nothing is marked done
  python run_pipeline.py --year 2017                # all folders of 2017 (resumable)
  python run_pipeline.py --year 2023 --max-folders 20
  python run_pipeline.py --year 2023 --year 2024
Stop gracefully: create an empty file named STOP in <output_dir>; the current
folder is finished first. Ctrl+C also works (the unfinished folder is redone).
"""
import argparse
import json
import os
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import import_deepfaune, load_config, setup_logging
from exif_tools import exif_table


def read_image(path):
    """Read via np.fromfile so non-ASCII (æøå) Windows paths work; returns BGR or None."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def folder_reachable(paths):
    """True if the folder of the first image can be listed, i.e. the (network) drive is there."""
    if not paths:
        return True
    try:
        os.listdir(os.path.dirname(paths[0]))
        return True
    except OSError:
        return False


def dir_ok(d):
    try:
        os.listdir(d)
        return True
    except OSError:
        return False


def drive_reachable(paths):
    """True if the drive / share root of the images (e.g. Z:\\) can be listed."""
    if not paths:
        return True
    root = Path(paths[0]).anchor or os.path.dirname(paths[0])
    try:
        os.listdir(root)
        return True
    except OSError:
        return False


def connection_ok(paths, ref_dir):
    """The drive answers AND a folder that worked earlier in this run can still be listed. A half-broken
    network/SSHFS mount often still shows Z:\\ itself while every sub-folder fails."""
    return drive_reachable(paths) and (ref_dir is None or dir_ok(ref_dir))


def wait_for_drive(paths, ref_dir, cfg, log, stop_file):
    """Poll until the connection is back. Returns False if it does not come back in time."""
    wait_min = float(cfg.get("drive_wait_minutes", 120))
    root = Path(paths[0]).anchor or os.path.dirname(paths[0])
    log.warning(f"Drive {root} not reachable (or its folders cannot be opened) - is it connected, and visible "
                f"to this window (do not use 'Run as administrator')? Waiting up to {wait_min:.0f} min ...")
    t_end = time.time() + 60 * wait_min
    while time.time() < t_end:
        if stop_file.exists():
            return False
        time.sleep(60)
        if folder_reachable(paths) or (ref_dir is not None and connection_ok(paths, ref_dir)):
            log.info("Drive reachable again - continuing.")
            return True
    return False


def move_into_place(tmp, final, log, tries=8):
    """Rename <folder>.tmp -> <folder>. Windows refuses to rename a folder while another program (virus
    scanner, search indexer, an Explorer window) has a file in it open, so retry for ~2 minutes and then
    copy the files over instead. done.json is copied last, so a folder only counts as done when complete."""
    err = None
    for i in range(tries):
        shutil.rmtree(final, ignore_errors=True)
        try:
            tmp.rename(final)
            return
        except OSError as e:
            err = e
            time.sleep(min(30, 2 * (i + 1)))
    log.warning(f"   could not rename {tmp.name} ({err}) - copying the files instead")
    final.mkdir(parents=True, exist_ok=True)
    for p in sorted(tmp.iterdir(), key=lambda q: q.name == "done.json"):
        for i in range(tries):
            try:
                shutil.copy2(p, final / p.name)
                break
            except OSError:
                if i == tries - 1:
                    raise
                time.sleep(min(30, 2 * (i + 1)))
    shutil.rmtree(tmp, ignore_errors=True)


def prefetched(paths, n_threads):
    """Yield (path, image, read_seconds) while reading ahead in background threads (bounded)."""
    def job(p):
        t = time.perf_counter()
        img = read_image(p)
        return p, img, time.perf_counter() - t

    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as ex:
        q = deque()
        it = iter(paths)
        for p in it:
            q.append(ex.submit(job, p))
            if len(q) >= 2 * max(1, n_threads):
                break
        while q:
            yield q.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(job, nxt))


def process_folder(paths, model, cfg, log, out_dir, timings=None, progress=None):
    """Run everything for one list of image paths and write results into out_dir.
    progress: optional callable(n_images_done_in_this_folder); may raise to abort."""
    t0 = time.perf_counter()
    exif = exif_table(cfg["exiftool"], paths,
                      full_json_out=(out_dir / "exif_full.json.gz") if cfg.get("save_full_exif_json") else None)
    t_exif = time.perf_counter() - t0

    det_rows, img_rows = [], []
    pend_crops, pend_rows = [], []
    animal_logits, bird_logits, embeds = [], [], []
    bs = int(cfg.get("classif_batch_size", 8))
    t_read = t_det = t_cls = 0.0

    def flush():
        nonlocal t_cls
        if not pend_crops:
            return
        t = time.perf_counter()
        lg, bl, em = model.classify(pend_crops)
        t_cls += time.perf_counter() - t
        for r, k in zip(pend_rows, range(len(pend_crops))):
            det_rows[r]["arr_idx"] = len(animal_logits)
            animal_logits.append(lg[k])
            if bl is not None:
                bird_logits.append(bl[k])
            embeds.append(em[k])
        pend_crops.clear()
        pend_rows.clear()

    for n_done, (path, img, tr) in enumerate(prefetched(paths, cfg.get("prefetch_threads", 3)), 1):
        if progress is not None:
            progress(n_done - 1)
        t_read += tr
        row = {"path": path, "read_ok": img is not None, "n_animal_boxes": 0, "n_person_boxes": 0,
               "n_vehicle_boxes": 0, "max_weak_animal_conf": None, "img_h": None, "img_w": None}
        if img is None:
            img_rows.append(row)
            continue
        row["img_h"], row["img_w"] = img.shape[:2]
        t = time.perf_counter()
        try:
            dets = model.detect(img)
        except Exception as e:  # corrupt image etc.
            log.warning(f"detection failed for {path}: {e}")
            row["read_ok"] = False
            img_rows.append(row)
            continue
        t_det += time.perf_counter() - t
        for j, d in enumerate(dets):
            d["path"] = path
            d["box_no"] = j
            d["arr_idx"] = -1
            det_rows.append(d)
            if d["above_threshold"]:
                row[f"n_{d['det_category']}_boxes"] = row.get(f"n_{d['det_category']}_boxes", 0) + 1
            elif d["det_category"] == "animal":
                row["max_weak_animal_conf"] = max(row.get("max_weak_animal_conf") or 0.0, d["det_conf"])
            if d["det_category"] == "animal" and d["above_threshold"]:  # only these are classified
                pend_crops.append(model.crop(img, d))
                pend_rows.append(len(det_rows) - 1)
                if len(pend_crops) >= bs:
                    flush()
        img_rows.append(row)
    flush()

    images = pd.DataFrame(img_rows).merge(exif, on="path", how="left") if len(exif) else pd.DataFrame(img_rows)
    dets_df = pd.DataFrame(det_rows, columns=["path", "box_no", "det_category", "det_conf", "det_source",
                                              "above_threshold", "x1", "y1", "x2", "y2",
                                              "bbox_x", "bbox_y", "bbox_w", "bbox_h", "arr_idx"])
    images.to_parquet(out_dir / "images.parquet", index=False)
    dets_df.to_parquet(out_dir / "detections.parquet", index=False)
    arrays = {"animal_logits": np.array(animal_logits, dtype=np.float32).reshape(-1, len(model.animal_classes))}
    if model.with_birds:
        arrays["bird_logits"] = np.array(bird_logits, dtype=np.float32).reshape(-1, len(model.bird_classes))
    if cfg.get("save_embeddings", True):
        arrays["embeddings"] = np.array(embeds, dtype=np.float16).reshape(-1, model.embedding_dim)
    np.savez_compressed(out_dir / "arrays.npz", **arrays)

    total = time.perf_counter() - t0
    stats = dict(n_images=len(paths), n_read_ok=int(images["read_ok"].sum()), n_boxes=len(dets_df),
                 n_animal_boxes=int(((dets_df["det_category"] == "animal") & dets_df["above_threshold"]).sum()),
                 n_weak_boxes=int((~dets_df["above_threshold"].astype(bool)).sum()),
                 seconds_total=round(total, 1), seconds_exif=round(t_exif, 1), seconds_read=round(t_read, 1),
                 seconds_detect=round(t_det, 1), seconds_classify=round(t_cls, 1),
                 sec_per_image=round(total / max(1, len(paths)), 3))
    if timings is not None:
        timings.update(stats)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--year", action="append", default=[], help="year folder(s) to process; repeatable")
    ap.add_argument("--folder-id", action="append", default=[], help="specific folder_id(s) from folders.csv")
    ap.add_argument("--max-folders", type=int, default=None)
    ap.add_argument("--skip-renamed-copies", action="store_true",
                    help="skip renamed copies (manual labels in file name); they are otherwise used for validation")
    ap.add_argument("--benchmark", type=int, default=None,
                    help="process N images from a few random folders, report timing, mark nothing done")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = setup_logging(cfg, "run_pipeline")
    files = pd.read_parquet(cfg["_manifest_dir"] / "files.parquet",
                            columns=["path", "folder_id", "year", "renamed_copy"])
    if args.skip_renamed_copies:
        files = files[~files["renamed_copy"]]
    folders = pd.read_csv(cfg["_manifest_dir"] / "folders.csv", dtype={"year": str})

    if not (Path(cfg["exiftool"]).exists() or shutil.which(cfg["exiftool"])):
        raise SystemExit(f"exiftool not found at {cfg['exiftool']} - set 'exiftool' in config.yaml")
    detectTools, classifTools = import_deepfaune(cfg)
    from df_multibox import MultiBoxDeepFaune
    log.info(f"Loading DeepFaune models (detector={cfg['detector']}, device={cfg.get('device')}) ...")
    model = MultiBoxDeepFaune(cfg, detectTools, classifTools)

    # ---------------------------------------------------------------- benchmark
    if args.benchmark:
        rng = np.random.default_rng(0)
        big = folders[folders["n_files"] >= 50]
        if big.empty:
            big = folders.nlargest(4, "n_files")
        pick = big.sample(n=min(4, len(big)), random_state=0)["folder_id"]
        per = max(1, args.benchmark // len(pick))
        paths = []
        for fid in pick:
            fp = files.loc[files["folder_id"] == fid, "path"].tolist()
            start = int(rng.integers(0, max(1, len(fp) - per)))
            paths += fp[start:start + per]
        out = cfg["_out"] / "benchmark"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        st = process_folder(paths, model, cfg, log, out)
        log.info("BENCHMARK " + json.dumps(st))
        n_all = len(files)
        log.info(f"=> {st['sec_per_image']} s/image; all {n_all:,} images would take "
                 f"~{st['sec_per_image'] * n_all / 86400:.1f} days of continuous running")
        for y, n in files.groupby("year").size().items():
            log.info(f"   {y}: {n:,} images ~ {st['sec_per_image'] * n / 86400:.1f} days")
        return

    # ---------------------------------------------------------------- normal run
    todo = folders
    if args.year:
        todo = todo[todo["year"].astype(str).isin(args.year)]
    if args.folder_id:
        todo = todo[todo["folder_id"].isin(args.folder_id)]
    groups = files.groupby("folder_id")["path"].apply(list)
    stop_file = cfg["_out"] / "STOP"
    done_n, t_start, imgs_done = 0, time.time(), 0
    remaining_imgs = 0
    pending, skipped = [], []
    ref_dir = None          # a folder known to exist (last one processed) - tells a moved folder from a dead drive
    missing_in_row = crashes_in_row = 0
    failed = []
    for _, f in todo.iterrows():
        final = cfg["_folders_dir"] / str(f["year"]) / f["folder_id"]
        if (final / "done.json").exists():
            if ref_dir is None and groups.get(f["folder_id"]):
                ref_dir = os.path.dirname(groups.get(f["folder_id"])[0])
            continue
        pending.append(f)
        remaining_imgs += int(f["n_files"])
    log.info(f"{len(pending)} folders / {remaining_imgs:,} images to process")

    for f in pending:
        if args.max_folders is not None and done_n >= args.max_folders:
            break
        if stop_file.exists():
            log.info("STOP file found - exiting.")
            break
        final = cfg["_folders_dir"] / str(f["year"]) / f["folder_id"]
        tmp = final.with_name(final.name + ".tmp")
        paths = groups.get(f["folder_id"], [])
        # A folder is only marked done when its images could be read. If many images fail, the network
        # drive has probably dropped out: wait for it to come back and redo the folder (once); if it does
        # not come back, stop the run instead of marking the remaining folders as done.
        max_unread = float(cfg.get("max_unreadable_fraction", 0.1))
        drive_lost = folder_missing = folder_failed = crash_stop = False
        for attempt in (1, 2):
            if not folder_reachable(paths):
                time.sleep(20)                 # short hiccup?
            if not folder_reachable(paths):
                # Only call the folder 'moved' if the connection demonstrably works (a folder that worked
                # earlier can still be opened) and this is not the 3rd missing folder in a row.
                if (not connection_ok(paths, ref_dir) or (ref_dir is None and missing_in_row >= 2)
                        or missing_in_row >= 5):
                    if not wait_for_drive(paths, ref_dir if missing_in_row < 5 else None, cfg, log, stop_file):
                        drive_lost = True
                        break
                if not folder_reachable(paths):
                    folder_missing = True      # connection works, this folder is not there (moved / renamed?)
                    break
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            log.info(f"[{f['folder_id']}] {f['folder']}  ({len(paths)} images)" + (" - retry" if attempt > 1 else ""))
            try:
                st = process_folder(paths, model, cfg, log, tmp)
            except Exception:
                # e.g. the network drive dropped out while ExifTool / the image reader was busy
                log.exception(f"[{f['folder_id']}] error while processing this folder (attempt {attempt})")
                crashes_in_row += 1
                if crashes_in_row >= 3:
                    log.error("3 errors in a row - stopping. The error is shown above; send it to the "
                              "developer if it is not a drive problem.")
                    crash_stop = True
                    break
                if not connection_ok(paths, ref_dir) and not wait_for_drive(paths, ref_dir, cfg, log, stop_file):
                    drive_lost = True
                    break
                if attempt == 1:
                    continue                   # redo the folder once
                folder_failed = True
                break
            crashes_in_row = 0
            n_bad = st["n_images"] - st["n_read_ok"]
            if n_bad <= max_unread * st["n_images"]:
                break
            log.warning(f"   {n_bad} of {st['n_images']} images could not be read")
            if attempt == 1:
                continue                       # check the drive and redo the folder once
            if not connection_ok(paths, ref_dir) and not wait_for_drive(paths, ref_dir, cfg, log, stop_file):
                drive_lost = True
                break
            log.warning("   still unreadable after a retry although the folder is reachable - marking it done "
                        "(listed by check_folders.py)")
        if folder_failed:
            shutil.rmtree(tmp, ignore_errors=True)
            log.warning(f"[{f['folder_id']}] failed twice - skipped, not marked done (the next run tries it again)")
            failed.append(f["folder"])
            continue
        if folder_missing:
            shutil.rmtree(tmp, ignore_errors=True)
            log.warning(f"[{f['folder_id']}] folder not found on the drive (moved or renamed since the file "
                        f"list was made?) - skipped, not marked done: {os.path.dirname(paths[0])}")
            skipped.append(f["folder"])
            missing_in_row += 1
            continue
        if crash_stop:
            shutil.rmtree(tmp, ignore_errors=True)
            break
        if drive_lost:
            shutil.rmtree(tmp, ignore_errors=True)
            log.error("Image drive not reachable - stopping. Reconnect the drive and start the run again; "
                      "it continues with this folder.")
            break
        missing_in_row = 0
        if paths:
            ref_dir = os.path.dirname(paths[0])
        st.update(folder=f["folder"], folder_id=f["folder_id"], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(tmp / "done.json", "w", encoding="utf-8") as fh:
            json.dump(st, fh, indent=1, ensure_ascii=False)
        move_into_place(tmp, final, log)
        done_n += 1
        imgs_done += len(paths)
        rate = imgs_done / max(1e-9, time.time() - t_start)
        left = (remaining_imgs - imgs_done) / max(rate, 1e-9)
        log.info(f"   done: {st['sec_per_image']} s/img, {st['n_animal_boxes']} animal boxes | "
                 f"overall {rate:.2f} img/s, ETA for selection {left / 3600:.1f} h")
    if failed:
        log.warning(f"{len(failed)} folders failed with an error (see above) and were skipped; the next run "
                    f"tries them again.")
    if skipped:
        log.warning(f"{len(skipped)} folders were skipped because they no longer exist on the drive "
                    f"(see the warnings above); update the file list if they were moved.")
    log.info("Finished.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # put the error into the log file too (the console window may be gone by the time someone looks)
        import logging
        logging.getLogger("run_pipeline").exception("run_pipeline stopped with an error")
        raise
