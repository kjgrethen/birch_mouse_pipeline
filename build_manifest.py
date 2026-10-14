"""Step 1 - turn the big file list into a manifest.

Writes to <output_dir>/manifest/:
  files.parquet        one row per image (path, folder_id, year, deployment, manual label ...)
  folders.csv          one row per leaf folder = one processing job
  deployments.csv      one row per camera deployment - fill in coordinates / utc offset here
                       (existing values are kept when you re-run this script)

Usage:  python build_manifest.py [--config config.yaml]
"""
import argparse
import codecs

import pandas as pd

from common import folder_id, load_config, load_species_lookup, parse_image_path, remap, setup_logging


def read_file_list(path):
    with open(path, "rb") as f:
        head = f.read(4)
    if head.startswith(codecs.BOM_UTF16_LE) or head.startswith(codecs.BOM_UTF16_BE):
        enc = "utf-16"
    else:
        enc = "utf-8-sig"
    with open(path, encoding=enc) as f:
        for line in f:
            line = line.strip()
            if line and line.lower().endswith((".jpg", ".jpeg")):
                yield line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "manifest")

    lookup = load_species_lookup(cfg)   # species_helper.csv -> manual species codes in file names
    # folder-level info is parsed once per folder (keeps memory low for 4M paths)
    folder_info = {}
    paths, fkeys, fnames, renamed, lraw, lsp = [], [], [], [], [], []
    for i, p in enumerate(read_file_list(cfg["file_list"])):
        d = parse_image_path(p, lookup)  # metadata from the path as written in the list
        p = remap(p, cfg)                # path actually used for reading
        if d["folder"] not in folder_info:
            folder_info[d["folder"]] = {k: d[k] for k in
                                        ("folder", "year", "project", "deployment_dir", "deployment_name", "camera_no")}
            folder_info[d["folder"]]["folder_id"] = folder_id(d["folder"], d["year"])
        paths.append(p)
        fkeys.append(d["folder"])
        fnames.append(d["filename"])
        renamed.append(d["renamed_copy"])
        lraw.append(d["manual_label_raw"])
        lsp.append(d["manual_species"])
        if (i + 1) % 500000 == 0:
            log.info(f"  parsed {i+1:,} paths")
    fi = pd.DataFrame(folder_info.values())
    files = pd.DataFrame({"path": paths, "folder": fkeys, "filename": fnames, "renamed_copy": renamed,
                          "manual_label_raw": lraw, "manual_species": lsp})
    del paths, fkeys, fnames, renamed, lraw, lsp
    fi["camera_no"] = fi["camera_no"].astype("Int64")
    files = files.merge(fi, on="folder", how="left")
    files["deployment_id"] = files["deployment_dir"]
    md = cfg["_manifest_dir"]
    files.to_parquet(md / "files.parquet", index=False)
    log.info(f"{len(files):,} images, {files['folder_id'].nunique():,} folders")

    folders = (
        files.groupby(["folder_id", "folder", "year", "project", "deployment_id", "deployment_name", "camera_no"],
                      dropna=False)
        .agg(n_files=("path", "size"), n_renamed=("renamed_copy", "sum"))
        .reset_index()
        .sort_values(["year", "folder"])
    )
    folders.to_csv(md / "folders.csv", index=False, encoding="utf-8")

    dep = (
        files.groupby(["deployment_id", "year", "project", "deployment_name", "camera_no"], dropna=False)
        .agg(n_files=("path", "size"))
        .reset_index()
    )
    for c in ["site_name", "latitude", "longitude", "utc_offset_hours", "notes"]:
        dep[c] = pd.NA
    dep_path = md / "deployments.csv"
    if dep_path.exists():  # keep what the user already filled in
        old = pd.read_csv(dep_path, encoding="utf-8")
        keep = ["deployment_id", "site_name", "latitude", "longitude", "utc_offset_hours", "notes"]
        dep = dep.drop(columns=keep[1:]).merge(old[[c for c in keep if c in old]], on="deployment_id", how="left")
    dep.to_csv(dep_path, index=False, encoding="utf-8")

    log.info("Images per year:\n" + files.groupby("year").size().to_string())
    log.info(f"Renamed copies (manual labels etc. in file name): {int(files['renamed_copy'].sum()):,}")
    log.info(f"Manifest written to {md}")


if __name__ == "__main__":
    main()
