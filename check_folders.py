"""Read-only health check of the finished image folders (per_folder/<year>/<folder_id>/).

For every year: how many folders/images are marked done, how many images could actually be read,
how many have a camera capture time (EXIF), and how many have the original camera file name.
Folders where more than 10 % of the images could not be read (max_unreadable_fraction) are listed in
output/logs/unreadable_folders.csv.

    python check_folders.py                       # all years; read-only
    python check_folders.py --year 2023
    python check_folders.py --reset-unreadable    # mark those folders as NOT done, so the next pipeline
                                                  # run redoes them (done.json -> done_unreadable.json)
Nothing is deleted.
"""
import argparse
import json

import pandas as pd

from common import ORIGINAL_NAME_RE, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--year", action="append", default=[])
    ap.add_argument("--reset-unreadable", action="store_true",
                    help="rename done.json of the listed folders so the pipeline redoes them")
    a = ap.parse_args()
    cfg = load_config(a.config)
    max_unread = float(cfg.get("max_unreadable_fraction", 0.1))
    root = cfg["_folders_dir"]
    years = a.year or sorted(p.name for p in root.iterdir() if p.is_dir())
    rows, bad = [], []
    for y in years:
        for f in sorted((root / y).iterdir()):
            dj = f / "done.json"
            if not f.is_dir() or not dj.exists():
                continue
            st = json.loads(dj.read_text(encoding="utf-8"))
            r = dict(year=y, folder_id=f.name, folder=st.get("folder"), finished=st.get("finished"),
                     n_images=st.get("n_images", 0), n_read_ok=st.get("n_read_ok", 0),
                     sec_per_image=st.get("sec_per_image"))
            try:
                im = pd.read_parquet(f / "images.parquet")
                r["n_exif_time"] = int(im["exif_datetime"].notna().sum()) if "exif_datetime" in im else 0
                names = im["path"].map(lambda p: p.replace("\\", "/").rsplit("/", 1)[-1])
                r["n_original_name"] = int(names.map(lambda n: bool(ORIGINAL_NAME_RE.match(n))).sum())
                r["example_name"] = names.iloc[0] if len(names) else None
                r["models"] = ";".join(sorted(im["model"].dropna().astype(str).unique())) if "model" in im else ""
            except Exception as e:
                r["error"] = str(e)
            rows.append(r)
            if r["n_images"] and r["n_images"] - r["n_read_ok"] > max_unread * r["n_images"]:
                bad.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        print("no finished folders found")
        return
    for c in ("n_exif_time", "n_original_name"):
        if c not in df:
            df[c] = 0
    for c in ("example_name", "models"):
        if c not in df:
            df[c] = None
    summ = df.groupby("year").agg(folders=("folder_id", "size"), images=("n_images", "sum"),
                                  read_ok=("n_read_ok", "sum"), with_exif_time=("n_exif_time", "sum"),
                                  original_name=("n_original_name", "sum"),
                                  sec_per_image=("sec_per_image", "median"),
                                  first_done=("finished", "min"), last_done=("finished", "max"))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print(summ.to_string())
    print()
    if bad:
        b = pd.DataFrame(bad)
        out = cfg["_log_dir"] / "unreadable_folders.csv"
        b.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{len(b)} folders where more than {max_unread:.0%} of the images could not be read -> {out}")
        print(b.groupby("year").agg(folders=("folder_id", "size"), images=("n_images", "sum"),
                                    read_ok=("n_read_ok", "sum"), first=("finished", "min"),
                                    last=("finished", "max")).to_string())
        if a.reset_unreadable:
            for r in bad:
                f = root / r["year"] / r["folder_id"]
                (f / "done.json").replace(f / "done_unreadable.json")
            print(f"\n{len(b)} folders reset: the next pipeline run redoes them "
                  f"(about {b['n_images'].sum():,} images).")
        else:
            print("\nTo redo them: python check_folders.py --reset-unreadable")
    else:
        print(f"all folders: at most {max_unread:.0%} of the images unreadable")
    print("\nexample file names / camera models per year:")
    for y, g in df.groupby("year"):
        print(f"  {y}: {g['example_name'].dropna().head(3).tolist()}  models: "
              f"{sorted(set(';'.join(g['models'].fillna('')).split(';')) - {''})[:5]}")


if __name__ == "__main__":
    main()
