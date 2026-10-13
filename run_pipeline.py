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


def process_folder(paths, model, cfg, log, out_dir, timings=None):
    """Run everything for one list of image paths and write results into out_dir."""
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

    for path, img, tr in prefetched(paths, cfg.get("prefetch_threads", 3)):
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
    pending = []
    for _, f in todo.iterrows():
        final = cfg["_folders_dir"] / str(f["year"]) / f["folder_id"]
        if (final / "done.json").exists():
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
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        paths = groups.get(f["folder_id"], [])
        log.info(f"[{f['folder_id']}] {f['folder']}  ({len(paths)} images)")
        st = process_folder(paths, model, cfg, log, tmp)
        st.update(folder=f["folder"], folder_id=f["folder_id"], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(tmp / "done.json", "w", encoding="utf-8") as fh:
            json.dump(st, fh, indent=1, ensure_ascii=False)
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
        done_n += 1
        imgs_done += len(paths)
        rate = imgs_done / max(1e-9, time.time() - t_start)
        left = (remaining_imgs - imgs_done) / max(rate, 1e-9)
        log.info(f"   done: {st['sec_per_image']} s/img, {st['n_animal_boxes']} animal boxes | "
                 f"overall {rate:.2f} img/s, ETA for selection {left / 3600:.1f} h")
    log.info("Finished.")


if __name__ == "__main__":
    main()
