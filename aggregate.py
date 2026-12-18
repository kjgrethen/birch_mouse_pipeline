"""Step 3 - labels, 5-image sequences, counts, metadata join -> final tables.

Reads the per-folder results (no model is run, so you can re-run this with a
different threshold in minutes) and writes to <output_dir>/final/ :

  observations_<tag>.csv     MAIN TABLE: one row per sequence x species, with MaxN count
                             (+ 'empty' rows so every sequence is present) and sequence metadata
  sequences_<tag>.csv        one row per sequence (DeepFaune-style main label, counts, metadata)
  images_<tag>.parquet       one row per image (all EXIF / Reconyx fields, image-level label)
  detections_<tag>.parquet   one row per bounding box with species, scores, sequence-corrected species
  validation_labelled_<tag>.csv   predictions vs. manual labels found in file names
(<tag> = year, or 'all'). Parquet is read in R with arrow::read_parquet().

Usage:  python aggregate.py --year 2017      python aggregate.py --all
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (ORIGINAL_NAME_RE, import_deepfaune, load_config, load_species_lookup, parse_manual_label,
                    setup_logging)
from df_multibox import DEFAULT_TEMPERATURE_IMAGE, DEFAULT_TEMPERATURE_SEQ, label_from_logits

EMPTY, HUMAN, VEHICLE, UNDEF, MICRO = "empty", "human", "vehicle", "undefined", "micromammal"


def assign_sequences(img, cfg):
    """img: images of ONE folder. Adds seq_no (1..n) using Reconyx 'n of 5' + event number, time fallback."""
    img = img.sort_values(["camera_datetime", "seq_index", "filename"], na_position="last").copy()
    maxgap = float(cfg.get("seq_maxgap_with_reconyx", 120))
    maxlag = float(cfg.get("seq_maxlag_fallback", 10))
    t = img["camera_datetime"].to_numpy()
    si = img["seq_index"].to_numpy(dtype=float)
    ev = img["event_number"].to_numpy(dtype=float)
    seq = np.zeros(len(img), dtype=int)
    cur = 1
    for i in range(len(img)):
        if i > 0:
            gap = (t[i] - t[i - 1]) / np.timedelta64(1, "s") if not (pd.isna(t[i]) or pd.isna(t[i - 1])) else None
            if not np.isnan(si[i]) and not np.isnan(si[i - 1]):
                new = (si[i] == 1) or (si[i] <= si[i - 1]) or (gap is None) or (gap > maxgap)
                if not np.isnan(ev[i]) and not np.isnan(ev[i - 1]) and ev[i] != ev[i - 1]:
                    new = True
            else:
                new = (gap is None) or (gap > maxlag)
            if new:
                cur += 1
        seq[i] = cur
    img["seq_no"] = seq
    return img


EXIF_KEY = ["serial_number", "exif_datetime", "sequence_raw"]  # identifies the same camera frame


def exif_key(df):
    """Tuple key per row; None when there is no EXIF capture time (= not a camera image)."""
    cols = [df[c] if c in df else pd.Series([None] * len(df), index=df.index) for c in EXIF_KEY]
    return [None if pd.isna(t[1]) else tuple("" if pd.isna(v) else str(v) for v in t) for t in zip(*cols)]


def original_keys(fdirs):
    """EXIF keys of all images that still carry their original camera name (RCNX####/IMG_####)."""
    keys = set()
    for fdir in fdirs:
        cols = ["path"] + EXIF_KEY
        try:
            im = pd.read_parquet(fdir / "images.parquet", columns=cols)
        except Exception:
            continue
        orig = im[im["path"].map(lambda p: bool(ORIGINAL_NAME_RE.match(Path(p.replace("\\", "/")).name)))]
        keys.update(k for k in exif_key(orig) if k is not None)
    return keys


def process_folder(fdir, cls, cfg, forbidden_idx, orig_keys=frozenset(), lookup=None):
    thr = float(cfg["classif_threshold"])
    img = pd.read_parquet(fdir / "images.parquet")
    det = pd.read_parquet(fdir / "detections.parquet")
    arr = np.load(fdir / "arrays.npz")
    alog = arr["animal_logits"]
    # bird_classification: false -> all birds stay 'bird' (bird head ignored even if it was run)
    use_birds = bool(cfg.get("bird_classification", True)) and "bird_logits" in arr.files
    blog = arr["bird_logits"] if use_birds else None
    A, B = cls.txt_animalclasses["en"], cls.txt_birdclasses["en"]
    # below-threshold boxes are kept aside: not used for labels/counts, only for the filter flag
    if "above_threshold" not in det:
        det["above_threshold"] = True
    det["above_threshold"] = det["above_threshold"].astype(bool)
    weak = det[~det["above_threshold"]].copy()
    det = det[det["above_threshold"]].copy()
    possible_conf = float(cfg.get("possible_animal_conf", 0.3))

    # ---- per-detection species
    det["species"], det["species_score"], det["species_top1"], det["species_top2"], det["species_top2_score"] = \
        None, np.nan, None, None, np.nan
    for i in det.index[det["det_category"] == "animal"]:
        k = int(det.at[i, "arr_idx"])
        lab = label_from_logits(alog[k], None if blog is None else blog[k], A, B, thr, forbidden_idx,
                                DEFAULT_TEMPERATURE_IMAGE)
        det.loc[i, ["species", "species_score", "species_top1", "species_top2", "species_top2_score"]] = lab
    det.loc[det["det_category"] == "person", "species"] = HUMAN
    det.loc[det["det_category"] == "vehicle", "species"] = VEHICLE

    # ---- manual labels in file names + what to do with renamed files
    #   original          RCNX####.JPG / IMG_####.JPG
    #   renamed_in_place  renamed (e.g. IMG_0002_Mgla.JPG), no original with the same EXIF frame exists
    #                     -> it IS the original: kept in sequences and counts, with its manual label
    #   duplicate_copy    an original (or an earlier copy) of the same frame exists -> left out
    #   non_camera        renamed and no camera EXIF (maps, aerial photos ...) -> left out
    img["filename"] = img["path"].map(lambda p: Path(p.replace("\\", "/")).name)
    parsed = [parse_manual_label(f, lookup) for f in img["filename"]]
    img["renamed_copy"] = [x["renamed"] for x in parsed]
    for col in ("label_raw", "species", "count", "uncertain", "latin", "common", "df_category", "unmatched"):
        img["manual_" + col] = [x[col] for x in parsed]
    keys = exif_key(img)
    status, seen = [], set()
    for ren, k in zip(img["renamed_copy"], keys):
        if not ren:
            status.append("original")
        elif k is None:
            status.append("non_camera")
        elif k in orig_keys or k in seen:
            status.append("duplicate_copy")
        else:
            status.append("renamed_in_place")
            seen.add(k)
    img["rename_status"] = status
    for c in ("seq_index", "event_number"):
        if c not in img:
            img[c] = np.nan
    if "camera_datetime" not in img:
        img["camera_datetime"] = pd.NaT
    in_seq = img["rename_status"].isin(["original", "renamed_in_place"]) & img["read_ok"].fillna(False).astype(bool)
    orig = assign_sequences(img[in_seq], cfg)
    img = pd.concat([orig, img[~in_seq].assign(seq_no=-1)], ignore_index=True)
    fid = fdir.name
    img["folder_id"] = fid
    img["seq_id"] = np.where(img["seq_no"] > 0, [f"{fid}_s{n:05d}" for n in img["seq_no"]], None)
    det = det.merge(img[["path", "seq_id"]], on="path", how="left")
    weak = weak.merge(img[["path", "seq_id"]], on="path", how="left")
    weak_max = weak[weak["det_category"] == "animal"].groupby("seq_id")["det_conf"].max()

    # ---- image-level label (DeepFaune style, best animal box of the image)
    img_lab = {}
    for p, g in det[det["det_category"] == "animal"].groupby("path"):
        k = int(g.sort_values("det_conf", ascending=False)["arr_idx"].iloc[0])
        img_lab[p] = label_from_logits(alog[k], None if blog is None else blog[k], A, B, thr, forbidden_idx,
                                       DEFAULT_TEMPERATURE_IMAGE)[:2]

    def image_label(r):
        if r["path"] in img_lab:
            return img_lab[r["path"]]
        if r.get("n_person_boxes", 0) > 0:
            return (HUMAN, 1.0)
        if r.get("n_vehicle_boxes", 0) > 0:
            return (VEHICLE, 1.0)
        return (EMPTY, 1.0) if r.get("read_ok", True) else ("read_error", np.nan)
    il = img.apply(image_label, axis=1)
    img["image_label"] = [x[0] for x in il]
    img["image_score"] = [x[1] for x in il]

    # ---- sequence-level label: average logits of the best animal box per image (DeepFaune logic)
    det["species_final"] = det["species"]
    det["relabelled_by_sequence"] = False
    det_by_seq = {k: g for k, g in det[det["seq_id"].notna()].groupby("seq_id")}
    seq_rows, obs_rows, det_out = [], [], [det[det["seq_id"].isna()]]
    for sid, gi in img[img["seq_id"].notna()].groupby("seq_id"):
        gd = det_by_seq.get(sid, det.iloc[0:0]).copy()
        ga = gd[gd["det_category"] == "animal"]
        if len(ga):
            best = ga.sort_values("det_conf", ascending=False).groupby("path").head(1)
            ks = best["arr_idx"].astype(int).to_numpy()
            T = DEFAULT_TEMPERATURE_IMAGE if len(ks) == 1 else DEFAULT_TEMPERATURE_SEQ
            mbird = None if blog is None else blog[ks].mean(axis=0)
            seq_label, seq_score, seq_top1, _, _ = label_from_logits(alog[ks].mean(axis=0), mbird, A, B, thr,
                                                                      forbidden_idx, T)
            if seq_label != UNDEF:  # low-confidence boxes inherit a confident sequence label
                m = (gd["det_category"] == "animal") & (gd["species"] == UNDEF)
                gd.loc[m, "species_final"] = seq_label
                gd.loc[m, "relabelled_by_sequence"] = True
        elif (gd["det_category"] == "person").any():
            seq_label, seq_score, seq_top1 = HUMAN, 1.0, HUMAN
        elif (gd["det_category"] == "vehicle").any():
            seq_label, seq_score, seq_top1 = VEHICLE, 1.0, VEHICLE
        else:
            seq_label, seq_score, seq_top1 = EMPTY, 1.0, EMPTY
        det_out.append(gd)

        species_counts = {}
        for sp, gs in gd.groupby("species_final"):
            per_img = gs.groupby("path").size()
            species_counts[sp] = dict(
                maxn=int(per_img.max()), n_images_species=int(per_img.size), n_boxes=int(len(gs)),
                mean_score=float(gs["species_score"].mean()) if gs["species_score"].notna().any() else np.nan,
                max_score=float(gs["species_score"].max()) if gs["species_score"].notna().any() else np.nan,
                mean_det_conf=float(gs["det_conf"].mean()))
        animal_sp = [s for s in species_counts if s not in (HUMAN, VEHICLE)]
        other = [s for s in animal_sp if s not in (MICRO, UNDEF)]
        wmax = float(weak_max.get(sid, np.nan))
        thin = ("other_animal" if other else MICRO if MICRO in animal_sp else "undefined_animal" if animal_sp
                else HUMAN if HUMAN in species_counts else VEHICLE if VEHICLE in species_counts
                else "possible_animal" if wmax >= possible_conf else EMPTY)
        first = gi.sort_values(["camera_datetime", "seq_index"], na_position="last").iloc[0]
        animals_per_img = gd[gd["det_category"] == "animal"].groupby("path").size()
        seq = dict(
            seq_id=sid, folder_id=fid, path_first=first["path"], n_images=len(gi),
            start=gi["camera_datetime"].min(), end=gi["camera_datetime"].max(),
            thin_class=thin, has_micromammal=MICRO in animal_sp, max_weak_animal_conf=wmax, other_species=";".join(sorted(other)) or None,
            seq_label=seq_label, seq_score=seq_score, seq_top1=seq_top1,
            maxn_animals=int(animals_per_img.max()) if len(animals_per_img) else 0,
            n_species=len([s for s in animal_sp if s != UNDEF]),
            species_summary="; ".join(f"{s} ({v['maxn']})" for s, v in
                                      sorted(species_counts.items(), key=lambda kv: -kv[1]["maxn"])) or EMPTY,
        )
        for c in ("serial_number", "user_label", "model", "trigger_mode", "event_number", "moon_phase",
                  "seq_len", "ambient_light", "ambient_infrared", "battery_voltage", "flash", "day_of_week"):
            seq[c] = first.get(c)
        seq["temperature_c"] = gi["temperature_c"].mean() if "temperature_c" in gi else np.nan
        seq_rows.append(seq)
        if not species_counts:
            obs_rows.append(dict(seq_id=sid, species=EMPTY, maxn=0, n_images_species=0, n_boxes=0))
        for sp, v in species_counts.items():
            obs_rows.append(dict(seq_id=sid, species=sp, **v))

    det = pd.concat(det_out + [weak], ignore_index=True)
    return img, det, pd.DataFrame(seq_rows), pd.DataFrame(obs_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--year", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "aggregate")
    _, cls = import_deepfaune(cfg)  # only class names are used, no model is loaded
    A = cls.txt_animalclasses["en"]
    forbidden_idx = [A.index(c) for c in cfg.get("forbidden_classes") or [] if c in A]

    folders = pd.read_csv(cfg["_manifest_dir"] / "folders.csv", dtype={"year": str, "camera_no": "Int64"})
    deps = pd.read_csv(cfg["_manifest_dir"] / "deployments.csv", encoding="utf-8", dtype={"camera_no": "Int64"})
    years = sorted(folders["year"].unique()) if (args.all or not args.year) else args.year
    if args.all:
        # each year separately (keeps memory low), then stack the small tables
        obs_all, seq_all = [], []
        for y in years:
            if aggregate_years([y], y, cfg, cls, folders, deps, forbidden_idx, log):
                obs_all.append(pd.read_csv(cfg["_final_dir"] / f"observations_{y}.csv", low_memory=False))
                seq_all.append(pd.read_csv(cfg["_final_dir"] / f"sequences_{y}.csv", low_memory=False))
        if obs_all:
            pd.concat(obs_all, ignore_index=True).to_csv(cfg["_final_dir"] / "observations_all.csv",
                                                         index=False, encoding="utf-8-sig")
            pd.concat(seq_all, ignore_index=True).to_csv(cfg["_final_dir"] / "sequences_all.csv",
                                                         index=False, encoding="utf-8-sig")
            log.info("Combined observations_all.csv / sequences_all.csv written "
                     "(images/detections stay per year).")
    else:
        aggregate_years(years, "_".join(years), cfg, cls, folders, deps, forbidden_idx, log)


def aggregate_years(years, tag, cfg, cls, folders, deps, forbidden_idx, log):
    I, D, S, O = [], [], [], []
    fdirs = []
    for y in years:
        ydir = cfg["_folders_dir"] / str(y)
        if ydir.exists():
            fdirs += [f for f in sorted(ydir.iterdir()) if f.is_dir() and (f / "done.json").exists()]
    n_planned = int(folders["year"].astype(str).isin([str(y) for y in years]).sum())
    if len(fdirs) < n_planned:
        log.warning(f"{n_planned - len(fdirs)} of {n_planned} folders are not finished yet: renamed copies whose "
                    f"original sits in an unfinished folder are treated as renamed_in_place until it is done")
    lookup = load_species_lookup(cfg)
    if lookup is None:
        log.warning("species_helper not found - manual species codes in file names are not mapped")
    okeys = original_keys(fdirs)  # first pass: which frames still exist under their original name
    for fdir in fdirs:
        i, d, s, o = process_folder(fdir, cls, cfg, forbidden_idx, okeys, lookup)
        I.append(i); D.append(d); S.append(s); O.append(o)
    if not I:
        log.info(f"No finished folders found for {tag}.")
        return False
    img = pd.concat(I, ignore_index=True)
    det = pd.concat(D, ignore_index=True)
    seq = pd.concat(S, ignore_index=True)
    obs = pd.concat(O, ignore_index=True)
    if "read_ok" in img:
        share = img.assign(ok=img["read_ok"].fillna(False).astype(bool)).groupby("folder_id")["ok"].mean()
        nbad = int((share < 1 - float(cfg.get("max_unreadable_fraction", 0.1))).sum())
        if nbad:
            log.warning(f"{tag}: in {nbad} folders most images could not be read (drive not reachable?) - "
                        f"results are incomplete. See 'python check_folders.py'.")
    if seq.empty or "folder_id" not in seq:
        n_ok = int(img["read_ok"].fillna(False).astype(bool).sum()) if "read_ok" in img else 0
        log.error(f"{tag}: no sequences - only {n_ok:,} of {len(img):,} images could be read. Probably the image "
                  f"drive was not reachable during the run: run 'python check_folders.py --reset-unreadable' "
                  f"and run the pipeline again for this year. No tables written for {tag}.")
        return False

    # ---- join folder / deployment metadata, timezone handling
    meta = folders[["folder_id", "folder", "year", "project", "deployment_id", "deployment_name", "camera_no"]]
    dep_cols = ["deployment_id", "site_name", "latitude", "longitude", "utc_offset_hours"]
    meta = meta.merge(deps[[c for c in dep_cols if c in deps]], on="deployment_id", how="left")
    default_off = cfg.get("default_utc_offset_hours")
    if default_off is not None:
        meta["utc_offset_hours"] = meta["utc_offset_hours"].fillna(float(default_off))
    meta["timezone_status"] = np.where(meta["utc_offset_hours"].notna(), "offset_set", "unknown_camera_local_time")

    img = img.merge(meta, on="folder_id", how="left")
    seq = seq.merge(meta, on="folder_id", how="left")
    for df, col in ((img, "camera_datetime"), (seq, "start"), (seq, "end")):
        df[col + "_utc"] = df[col] - pd.to_timedelta(df["utc_offset_hours"].astype(float), unit="h")
    seq["date"] = seq["start"].dt.date
    seq["time"] = seq["start"].dt.time

    obs = obs.merge(seq, on="seq_id", how="left")
    lead = ["year", "project", "deployment_name", "camera_no", "site_name", "latitude", "longitude",
            "seq_id", "date", "time", "start", "end", "start_utc", "timezone_status", "n_images",
            "thin_class", "species", "maxn", "n_images_species", "n_boxes", "mean_score", "max_score",
            "seq_label", "seq_score",
            "temperature_c", "moon_phase", "trigger_mode", "event_number", "serial_number", "user_label"]
    lead = list(dict.fromkeys(c for c in lead if c in obs))
    obs = obs[lead + [c for c in obs.columns if c not in lead]]

    out = cfg["_final_dir"]
    obs.to_csv(out / f"observations_{tag}.csv", index=False, encoding="utf-8-sig")
    seq.to_csv(out / f"sequences_{tag}.csv", index=False, encoding="utf-8-sig")
    img.to_parquet(out / f"images_{tag}.parquet", index=False)
    det = det.merge(img[["path", "folder_id", "year", "deployment_name", "camera_datetime"]], on="path", how="left")
    det.to_parquet(out / f"detections_{tag}.parquet", index=False)

    # ---- micromammal / undefined-animal pool for a future small-mammal model
    pool = det[(det["det_category"] == "animal") & det["species_final"].isin([MICRO, UNDEF])
               & det["seq_id"].notna()]  # duplicate copies have no sequence -> not counted twice
    pool = pool.merge(seq[["seq_id", "thin_class"]], on="seq_id", how="left")
    pool.drop(columns=["arr_idx"], errors="ignore").to_csv(out / f"micromammal_pool_{tag}.csv", index=False,
                                                          encoding="utf-8-sig")

    # ---- validation: images with a manual species in the file name
    lab = img[img["manual_species"].notna()].copy()
    if len(lab):
        def norm(label):  # DeepFaune label -> category used in species_helper.csv
            if not isinstance(label, str):
                return None
            return "bird" if label.startswith("bird") else label
        # sequence of the labelled frame: its own (renamed in place) or that of the original (copies)
        ins = img[img["seq_id"].notna()]
        key2seq = dict(zip(exif_key(ins), ins["seq_id"]))
        lab["eval_seq_id"] = [sid if isinstance(sid, str) else key2seq.get(k)
                              for sid, k in zip(lab["seq_id"], exif_key(lab))]
        seq_sp = (det[(det["det_category"] == "animal") & det["seq_id"].notna()]
                  .assign(cat=lambda x: x["species_final"].map(norm))
                  .groupby("seq_id")["cat"].agg(lambda c: set(c.dropna())))
        lab = lab.merge(seq[["seq_id", "thin_class", "seq_label", "species_summary"]]
                        .rename(columns={"seq_id": "eval_seq_id"}), on="eval_seq_id", how="left")
        exp = lab["manual_df_category"].fillna("").str.split(";")
        lab["expected_category"] = lab["manual_df_category"].fillna("(not a DeepFaune class)")
        lab["image_category"] = lab["image_label"].map(norm)
        lab["image_category_correct"] = [bool(set(e) & {p}) for e, p in zip(exp, lab["image_category"])]
        lab["sequence_category_correct"] = [bool(set(e) & seq_sp.get(sid, set())) if isinstance(sid, str) else False
                                            for e, sid in zip(exp, lab["eval_seq_id"])]
        lab["kept_by_filter"] = ~lab["thin_class"].isin([EMPTY]) & lab["thin_class"].notna()
        cols = ["path", "rename_status", "manual_label_raw", "manual_species", "manual_count", "manual_uncertain",
                "manual_latin", "manual_common", "expected_category", "image_label", "image_score",
                "image_category_correct", "n_animal_boxes", "eval_seq_id", "thin_class", "seq_label",
                "species_summary", "sequence_category_correct", "kept_by_filter"] + EXIF_KEY
        lab[cols].to_csv(out / f"validation_labelled_{tag}.csv", index=False, encoding="utf-8-sig")
        sure = lab[~lab["manual_uncertain"].fillna(False).astype(bool)]
        log.info(f"Validation: {len(lab)} images with a manual species "
                 f"({lab['rename_status'].value_counts().to_dict()}); without a sequence: "
                 f"{int(lab['eval_seq_id'].isna().sum())}")
        log.info(f"  kept by the filter (sequence not empty): {lab['kept_by_filter'].mean():.0%} | "
                 f"image category correct: {sure['image_category_correct'].mean():.0%} | "
                 f"sequence contains expected category: {sure['sequence_category_correct'].mean():.0%} "
                 f"(certain labels only, n={len(sure)})")
        log.info("Expected category vs image label:\n" +
                 pd.crosstab(lab["expected_category"], lab["image_category"].fillna("-")).to_string())
        log.info("Expected category vs sequence thinning class:\n" +
                 pd.crosstab(lab["expected_category"], lab["thin_class"].fillna("no sequence")).to_string())
    unm = img["manual_unmatched"].dropna()
    if len(unm):
        log.info("Code-like tokens in file names not found in species_helper.csv (consider adding): " +
                 ", ".join(f"{k} ({v})" for k, v in unm.str.split(";").explode().value_counts().items()))

    log.info(f"{len(img):,} images, {len(det):,} boxes, {len(seq):,} sequences -> {out}")
    log.info("Thinning classes (sequences):\n" + seq["thin_class"].value_counts().to_string())
    log.info("Sequence labels:\n" + seq["seq_label"].value_counts().to_string())
    return True


if __name__ == "__main__":
    main()
