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

from common import import_deepfaune, load_config, parse_manual_label, setup_logging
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


def process_folder(fdir, cls, cfg, forbidden_idx):
    thr = float(cfg["classif_threshold"])
    img = pd.read_parquet(fdir / "images.parquet")
    det = pd.read_parquet(fdir / "detections.parquet")
    arr = np.load(fdir / "arrays.npz")
    alog = arr["animal_logits"]
    blog = arr["bird_logits"] if "bird_logits" in arr.files else None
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

    # ---- sequences (renamed copies = manual-review duplicates are kept out of sequences)
    img["filename"] = img["path"].map(lambda p: Path(p.replace("\\", "/")).name)
    parsed = img["filename"].map(parse_manual_label)
    img["renamed_copy"] = [x[0] for x in parsed]
    img["manual_label_raw"] = [x[1] for x in parsed]
    img["manual_species"] = [x[2] for x in parsed]
    for c in ("seq_index", "event_number"):
        if c not in img:
            img[c] = np.nan
    if "camera_datetime" not in img:
        img["camera_datetime"] = pd.NaT
    in_seq = ~img["renamed_copy"] & img["read_ok"].fillna(False).astype(bool)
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
    for y in years:
        ydir = cfg["_folders_dir"] / str(y)
        if not ydir.exists():
            continue
        for fdir in sorted(ydir.iterdir()):
            if fdir.is_dir() and (fdir / "done.json").exists():
                i, d, s, o = process_folder(fdir, cls, cfg, forbidden_idx)
                I.append(i); D.append(d); S.append(s); O.append(o)
    if not I:
        log.info(f"No finished folders found for {tag}.")
        return False
    img = pd.concat(I, ignore_index=True)
    det = pd.concat(D, ignore_index=True)
    seq = pd.concat(S, ignore_index=True)
    obs = pd.concat(O, ignore_index=True)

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
    pool = det[(det["det_category"] == "animal") & det["species_final"].isin([MICRO, UNDEF])]
    pool = pool.merge(seq[["seq_id", "thin_class"]], on="seq_id", how="left")
    pool.drop(columns=["arr_idx"], errors="ignore").to_csv(out / f"micromammal_pool_{tag}.csv", index=False,
                                                          encoding="utf-8-sig")

    # ---- validation: renamed copies (manual review) -> their original image via EXIF identity
    lab = img[img["renamed_copy"] & img["manual_species"].notna()]
    if len(lab):
        key = ["serial_number", "exif_datetime", "sequence_raw"]
        origs = img[~img["renamed_copy"]].dropna(subset=key).drop_duplicates(subset=key)
        origs = origs.merge(seq[["seq_id", "seq_label", "thin_class", "species_summary"]], on="seq_id", how="left")
        v = lab[["path", "manual_label_raw", "manual_species", "image_label", "image_score", "n_animal_boxes"] + key]
        v = v.merge(origs[key + ["path", "image_label", "n_animal_boxes", "seq_id", "seq_label", "thin_class",
                                 "species_summary"]].rename(columns={"path": "original_path",
                                                                     "image_label": "original_image_label",
                                                                     "n_animal_boxes": "original_n_animal_boxes"}),
                    on=key, how="left")
        v.to_csv(out / f"validation_labelled_{tag}.csv", index=False, encoding="utf-8-sig")
        found = v["seq_id"].notna()
        log.info(f"Validation: {len(v)} manually labelled copies, {int(found.sum())} matched to their original; "
                 f"animal detected in labelled image: {(v['n_animal_boxes'] > 0).mean():.0%}; "
                 f"sequence not empty: {(v.loc[found, 'thin_class'] != EMPTY).mean() if found.any() else float('nan'):.0%}")
        log.info("Manual species vs sequence thinning class:\n" +
                 pd.crosstab(v["manual_species"], v["thin_class"].fillna("no_match")).to_string())

    log.info(f"{len(img):,} images, {len(det):,} boxes, {len(seq):,} sequences -> {out}")
    log.info("Thinning classes (sequences):\n" + seq["thin_class"].value_counts().to_string())
    log.info("Sequence labels:\n" + seq["seq_label"].value_counts().to_string())
    return True


if __name__ == "__main__":
    main()
