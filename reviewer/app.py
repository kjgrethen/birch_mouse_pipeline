"""Sequence reviewer for the DeepFaune pipeline output (local web app).

Start:   python reviewer/app.py            (opens http://127.0.0.1:5005 in your browser)
Options: --config path/to/config.yaml  --port 5005  --no-browser

Reads the tables written by aggregate.py (output_dir/final/*_<year>.*) and the
images from their original location. Your reviews (verdicts, labels, box
corrections) are stored in output_dir/reviews/reviews.sqlite - the pipeline
outputs and the images are never modified.

Design and workflow inspired by BatNet (Krivek et al. 2023, https://github.com/GabiK-bat/BatNet);
new implementation, no BatNet code. Detections and labels: DeepFaune (Rigoudy et al. 2023).
"""
import argparse
import io
import os
import sqlite3
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import load_config  # noqa: E402
import export  # noqa: E402
import jobs  # noqa: E402

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")
STATE = {}          # cfg, db path, taxonomy
CACHE = {}          # year -> dict of DataFrames
CACHE_LOCK = threading.Lock()

SEQ_COLS = ["seq_id", "folder_id", "deployment_name", "camera_no", "project", "start", "end", "n_images",
            "thin_class", "seq_label", "seq_score", "species_summary", "max_weak_animal_conf", "maxn_animals",
            "other_species", "temperature_c", "moon_phase", "serial_number", "user_label"]


# --------------------------------------------------------------------------- data
def resolve(ds):
    """Dataset id -> (final folder, file tag). '2017' = main pipeline year; 'p:<slug>' = reviewer project."""
    if ds and ds.startswith("p:"):
        slug = ds[2:]
        return STATE["cfg"]["_out"] / "projects" / slug / "final", slug
    return STATE["cfg"]["_final_dir"], ds


def available_datasets():
    out = [dict(id=y, label=f"Pipeline {y}", kind="pipeline")
           for y in sorted({p.stem.split("_", 1)[1] for p in STATE["cfg"]["_final_dir"].glob("sequences_*.csv")} - {"all"})]
    for p in jobs.list_projects(STATE["cfg"]):
        if p.get("has_results"):
            out.append(dict(id=f"p:{p['slug']}", label=f"Project: {p['name']}", kind="project"))
    return out


def available_years():
    return [d["id"] for d in available_datasets()]


def load_year(year):
    with CACHE_LOCK:
        if year in CACHE:
            return CACHE[year]
        fd, tag = resolve(year)
        seq = pd.read_csv(fd / f"sequences_{tag}.csv", low_memory=False)
        seq = seq[[c for c in SEQ_COLS if c in seq.columns]].copy()
        img_cols = ["path", "seq_id", "filename", "camera_datetime", "seq_index", "image_label", "image_score",
                    "n_animal_boxes", "img_w", "img_h", "temperature_c", "manual_species", "rename_status",
                    "max_weak_animal_conf"]
        img = pd.read_parquet(fd / f"images_{tag}.parquet")
        img = img[[c for c in img_cols if c in img.columns]]
        img = img[img["seq_id"].notna()]
        det_cols = ["path", "seq_id", "box_no", "det_category", "det_conf", "det_source", "above_threshold",
                    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "species", "species_score", "species_top2",
                    "species_top2_score", "species_final"]
        det = pd.read_parquet(fd / f"detections_{tag}.parquet")
        det = det[[c for c in det_cols if c in det.columns]]
        det = det[det["seq_id"].notna()]
        # per-sequence box statistics used for the label filter
        def norm(lab):
            if not isinstance(lab, str):
                return None
            return "bird" if lab.startswith("bird") else lab
        reg = det[det["above_threshold"].astype(bool)]
        seq = seq.merge(reg.groupby("seq_id")["det_conf"].max().rename("max_reg_conf"), on="seq_id", how="left")
        seq = seq.merge(det.groupby("seq_id")["det_conf"].max().rename("max_any_conf"), on="seq_id", how="left")
        seq["base_label"] = seq["seq_label"].map(norm).replace({"undefined": "undefined animal"})
        ex = reg[(reg["det_category"] == "animal")][["seq_id", "path", "species", "species_score", "det_conf"]].copy()
        ex["species"] = ex["species"].map(norm)
        ex = ex[ex["species"].notna() & (ex["species"] != "undefined")]
        # sorted tables + searchsorted lookups (much faster than groupby dicts for millions of rows)
        img = img.sort_values(["seq_id", "camera_datetime", "seq_index"], kind="stable").reset_index(drop=True)
        det = det.sort_values(["path", "box_no"], kind="stable").reset_index(drop=True)
        # plain arrays for the per-image summary (fast slicing)
        lab = np.where(det["det_category"] == "person", "human",
                       np.where(det["det_category"] == "vehicle", "vehicle",
                                det["species_final"].map(norm).fillna("undefined").astype(str)))
        det_np = dict(label=lab, conf=det["det_conf"].to_numpy(dtype=float),
                      above=det["above_threshold"].fillna(False).to_numpy(dtype=bool))
        data = dict(seq=seq, ex=ex, label_cache={}, img=img, img_keys=img["seq_id"].to_numpy(dtype=str),
                    img_paths=img["path"].to_numpy(dtype=str), det_np=det_np,
                    det=det, det_keys=det["path"].to_numpy(dtype=str), paths=set(img["path"]))
        CACHE[year] = data
        return data


def rows_for(data, table, key):
    keys = data[table + "_keys"]
    lo, hi = np.searchsorted(keys, key, "left"), np.searchsorted(keys, key, "right")
    return data[table].iloc[lo:hi] if hi > lo else None


def jsonable(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat(sep=" ")
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def records(df):
    return [{k: jsonable(v) for k, v in r.items()} for r in df.to_dict("records")]


# --------------------------------------------------------------------------- reviews db
def db():
    con = sqlite3.connect(STATE["db"])
    con.row_factory = sqlite3.Row
    return con


def init_db(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS seq_review (
        seq_id TEXT PRIMARY KEY, year TEXT, verdict TEXT, category TEXT, grp TEXT, species TEXT,
        count INTEGER, uncertain INTEGER, note TEXT, model_thin_class TEXT, model_label TEXT,
        reviewer TEXT, updated TEXT);
    CREATE TABLE IF NOT EXISTS box_review (
        seq_id TEXT, path TEXT, box_key TEXT, action TEXT, category TEXT, grp TEXT, species TEXT,
        bbox_x REAL, bbox_y REAL, bbox_w REAL, bbox_h REAL, reviewer TEXT, updated TEXT,
        PRIMARY KEY (path, box_key));
    """)
    # v1.2: biological taxonomy columns (category = DeepFaune class, species = latin name)
    for table in ("seq_review", "box_review"):
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col in TAX_COLS:
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT")
    con.commit()
    con.close()


TAX_COLS = ["tax_class", "tax_order", "family", "genus", "code"]
TAXA_FIELDS = ["deepfaune_class", "class", "order", "family", "family_common", "genus", "species", "codes",
               "common_name"]


# --------------------------------------------------------------------------- routes
@app.route("/")
def index():
    return send_from_directory(HERE / "static", "index.html")


@app.route("/api/meta")
def api_meta():
    return jsonify(years=available_years(), datasets=available_datasets(), taxa=STATE["taxa"],
                   high_conf=STATE["cfg"].get("classif_threshold", 0.8),
                   possible_animal_conf=STATE["cfg"].get("possible_animal_conf", 0.3))


def sequence_labels(data, min_conf, high_conf):
    """Main label per sequence (+ further species), given the reviewer's minimum box confidence.
    Returns a Series of lists, index aligned with data['seq'].

    - main label = DeepFaune's sequence label (logits averaged over the best box of each image).
      If that is 'undefined' but boxes are confidently identified (species score >= high_conf,
      box conf >= min_conf), the species with confident boxes on the most images wins
      (tie: higher summed score). One badger at 99 % is no longer outvoted by blurry frames.
    - a further species counts only if it has a confident box AND is seen on >= 2 images or on the
      same image as the main species. A lone odd frame (e.g. the rear half of a badger leaving the
      picture, called 'wild boar') stays visible in the per-image summary but is not a label."""
    key = (round(min_conf, 3), round(high_conf, 3))
    if key in data["label_cache"]:
        return data["label_cache"][key]
    seq, ex = data["seq"], data["ex"]
    reg = seq["max_reg_conf"].fillna(-1)
    anyc = seq["max_any_conf"].fillna(-1)
    primary = seq["base_label"].fillna("empty").copy()
    primary[(reg < min_conf) & (anyc >= min_conf)] = "possible animal"   # only weak boxes above min
    primary[anyc < min_conf] = "empty"                                     # nothing above min at all
    prim = dict(zip(seq["seq_id"], primary))
    vis = ex[ex["det_conf"] >= min_conf]
    strong = vis[vis["species_score"] >= high_conf]
    extras = {}
    if len(strong):
        vis_paths = {k: set(v) for k, v in vis.groupby(["seq_id", "species"])["path"]}
        g = (strong.groupby(["seq_id", "species"])
             .agg(n_img=("path", "nunique"), score=("species_score", "sum")).reset_index()
             .sort_values(["seq_id", "n_img", "score"], ascending=[True, False, False]))
        for sid, sp, n_img in zip(g["seq_id"], g["species"], g["n_img"]):
            p = prim.get(sid)
            if p == "undefined animal":          # first row of each sequence = best species
                prim[sid] = p = sp
                continue
            if sp == p:
                continue
            if n_img >= 2 or (vis_paths.get((sid, sp), set()) & vis_paths.get((sid, p), set())):
                extras.setdefault(sid, []).append(sp)
    labels = [[prim[s]] + sorted(extras.get(s, [])) for s in seq["seq_id"]]
    out = pd.Series(labels, index=seq.index)
    data["label_cache"][key] = out
    return out


def image_summary(data, seq_id, min_conf):
    """'badger (img 1, 2) · wild boar (img 4) · undefined (img 3, 5)' from the boxes >= min_conf
    (regular boxes only; weak boxes are counted separately)."""
    lo, hi = np.searchsorted(data["img_keys"], seq_id, "left"), np.searchsorted(data["img_keys"], seq_id, "right")
    where, weak = {}, set()
    d = data["det_np"]
    for i, path in enumerate(data["img_paths"][lo:hi], start=1):
        a, b = np.searchsorted(data["det_keys"], path, "left"), np.searchsorted(data["det_keys"], path, "right")
        for lab, conf, above in zip(d["label"][a:b], d["conf"][a:b], d["above"][a:b]):
            if not conf >= min_conf:
                continue
            if above:
                imgs = where.setdefault(lab, [])
                if i not in imgs:
                    imgs.append(i)
            else:
                weak.add(i)
    order = sorted(where, key=lambda k: (k == "undefined", -len(where[k]), where[k][0]))
    parts = [f"{k} (img {', '.join(map(str, where[k]))})" for k in order]
    if weak:
        parts.append(f"weak box (img {', '.join(map(str, sorted(weak)))})")
    return " · ".join(parts)


@app.route("/api/sequences")
def api_sequences():
    year = request.args.get("year")
    if year not in available_years():
        abort(404)
    data = load_year(year)
    seq = data["seq"]
    min_conf = float(request.args.get("min_conf") or 0)
    high_conf = float(request.args.get("high_conf") or STATE["cfg"].get("classif_threshold", 0.8))
    labels = sequence_labels(data, min_conf, high_conf)
    counts = {}
    for ls in labels:
        for x in ls:
            counts[x] = counts.get(x, 0) + 1
    q = seq.assign(labels=labels)
    want = [v for v in request.args.getlist("label") if v]
    if want:
        q = q[q["labels"].map(lambda ls: any(x in want for x in ls))]
    deps = [v for v in request.args.getlist("deployment") if v]
    if deps:
        q = q[q["deployment_name"].astype(str).isin(deps)]
    text = request.args.get("q", "").strip().lower()
    if text:
        q = q[q["species_summary"].astype(str).str.lower().str.contains(text, regex=False)
              | q["seq_id"].str.lower().str.contains(text, regex=False)]
    with db() as con:
        reviewed = {r["seq_id"]: r["verdict"] for r in con.execute(
            "SELECT seq_id, verdict FROM seq_review WHERE year=?", (year,))}
    rstate = request.args.get("reviewed", "all")
    if rstate == "no":
        q = q[~q["seq_id"].isin(reviewed)]
    elif rstate == "yes":
        q = q[q["seq_id"].isin(reviewed)]
    n_match = len(q)
    sort = request.args.get("sort", "time")
    if sort == "random":
        n = int(request.args.get("sample", 50) or 50)
        q = q.sample(n=min(n, len(q)), random_state=int(request.args.get("seed", 1) or 1))
    elif sort == "weak_conf":
        q = q.sort_values("max_weak_animal_conf", ascending=False, na_position="last")
    elif sort == "score":
        q = q.sort_values("seq_score", ascending=True, na_position="last")
    else:
        q = q.sort_values(["deployment_name", "start"])
    limit = int(request.args.get("limit", 500))
    out = records(q.head(limit).drop(columns=["labels"]))
    for r, ls in zip(out, q.head(limit)["labels"]):
        r["labels"] = ls
    for r in out:
        r["verdict"] = reviewed.get(r["seq_id"])
        r["image_summary"] = image_summary(data, r["seq_id"], min_conf)
    return jsonify(n_total=len(seq), n_match=n_match, n_reviewed=len(reviewed), items=out,
                   deployments=sorted(seq["deployment_name"].astype(str).unique()),
                   label_counts=counts)


@app.route("/api/sequence/<seq_id>")
def api_sequence(seq_id):
    year = request.args.get("year")
    data = load_year(year)
    imgs = rows_for(data, "img", seq_id)
    if imgs is None:
        abort(404)
    srow = data["seq"][data["seq"]["seq_id"] == seq_id]
    with db() as con:
        rev = con.execute("SELECT * FROM seq_review WHERE seq_id=?", (seq_id,)).fetchone()
        brev = {(r["path"], r["box_key"]): dict(r) for r in con.execute(
            "SELECT * FROM box_review WHERE seq_id=?", (seq_id,))}
    images = []
    for im in records(imgs):
        boxes = []
        dg = rows_for(data, "det", im["path"])
        if dg is not None:
            for b in records(dg):
                key = f"m{b['box_no']}"
                b["box_key"] = key
                b["review"] = brev.pop((im["path"], key), None)
                boxes.append(b)
        # boxes added by the reviewer
        for (p, key), r in list(brev.items()):
            if p == im["path"]:
                boxes.append(dict(box_key=key, det_category="animal", det_conf=None, det_source="manual",
                                  above_threshold=True, bbox_x=r["bbox_x"], bbox_y=r["bbox_y"],
                                  bbox_w=r["bbox_w"], bbox_h=r["bbox_h"], species_final=None, review=r))
                brev.pop((p, key))
        im["boxes"] = boxes
        images.append(im)
    sequence = records(srow)[0] if len(srow) else {"seq_id": seq_id}
    sequence["image_summary"] = image_summary(data, seq_id, float(request.args.get("min_conf") or 0))
    return jsonify(sequence=sequence, images=images, review=dict(rev) if rev else None)


@app.route("/api/image")
def api_image():
    year, path = request.args.get("year"), request.args.get("path")
    data = load_year(year)
    if path not in data["paths"]:          # only images that belong to the loaded tables
        abort(403)
    p = Path(path)
    if not p.exists():
        abort(404)
    w = request.args.get("w")
    if not w:
        return send_file(p, mimetype="image/jpeg", max_age=3600)
    from PIL import Image
    cache = STATE["cfg"]["_out"] / "reviewer_cache"
    cache.mkdir(exist_ok=True)
    import hashlib
    cp = cache / (hashlib.sha1(f"{path}|{w}".encode("utf-8")).hexdigest() + ".jpg")
    if not cp.exists():
        im = Image.open(p)
        im.draft("RGB", (int(w), int(w)))
        im = im.convert("RGB")
        im.thumbnail((int(w), int(w)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        cp.write_bytes(buf.getvalue())
    return send_file(cp, mimetype="image/jpeg", max_age=86400)


@app.route("/api/review", methods=["POST"])
def api_review():
    d = request.get_json(force=True)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    reviewer = d.get("reviewer") or ""
    with db() as con:
        if d.get("clear"):
            con.execute("DELETE FROM seq_review WHERE seq_id=?", (d["seq_id"],))
            con.execute("DELETE FROM box_review WHERE seq_id=?", (d["seq_id"],))
            return jsonify(ok=True)
        lab = d.get("label") or {}
        con.execute("""INSERT OR REPLACE INTO seq_review (seq_id, year, verdict, category, species, count,
                       uncertain, note, model_thin_class, model_label, reviewer, updated,
                       tax_class, tax_order, family, genus, code) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (d["seq_id"], d["year"], d.get("verdict"), lab.get("deepfaune_class"), lab.get("species"),
                     d.get("count"), int(bool(d.get("uncertain"))), d.get("note"), d.get("model_thin_class"),
                     d.get("model_label"), reviewer, now, lab.get("class"), lab.get("order"),
                     lab.get("family"), lab.get("genus"), lab.get("code")))
        for b in d.get("boxes", []):
            bl = b.get("label") or {}
            con.execute("""INSERT OR REPLACE INTO box_review (seq_id, path, box_key, action, category, species,
                           bbox_x, bbox_y, bbox_w, bbox_h, reviewer, updated, tax_class, tax_order, family,
                           genus, code) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (d["seq_id"], b["path"], b["box_key"], b.get("action"), bl.get("deepfaune_class"),
                         bl.get("species"), b.get("bbox_x"), b.get("bbox_y"), b.get("bbox_w"), b.get("bbox_h"),
                         reviewer, now, bl.get("class"), bl.get("order"), bl.get("family"), bl.get("genus"),
                         bl.get("code")))
    return jsonify(ok=True, updated=now)


@app.route("/api/taxa", methods=["POST"])
def api_add_taxon():
    """Add a taxon that is not in taxonomy.csv. Stored in output_dir/reviews/custom_taxa.csv."""
    d = request.get_json(force=True)
    row = {k: (d.get(k) or "").strip() for k in TAXA_FIELDS}
    if not row["deepfaune_class"] or not any(row[k] for k in ("class", "order", "family", "genus", "species")):
        return jsonify(ok=False, error="DeepFaune class and at least one taxonomic level are required"), 400
    key = tuple(row[k] for k in ("deepfaune_class", "class", "order", "family", "genus", "species"))
    if any(tuple(t[k] for k in ("deepfaune_class", "class", "order", "family", "genus", "species")) == key
           for t in STATE["taxa"]):
        return jsonify(ok=False, error="this taxon already exists"), 400
    path = STATE["custom_taxa"]
    new_file = not path.exists()
    pd.DataFrame([row], columns=TAXA_FIELDS).to_csv(path, mode="a", header=new_file, index=False,
                                                    encoding="utf-8")
    STATE["taxa"] = load_taxa()
    return jsonify(ok=True, taxa=STATE["taxa"])


# --------------------------------------------------------------------------- projects
JOBS = {}   # slug -> jobs.Job


def project_states():
    out = []
    for p in jobs.list_projects(STATE["cfg"]):
        j = JOBS.get(p["slug"])
        st = dict(j.state) if j else None
        if st and st.get("status") == "done" and not st.get("_cache_cleared"):
            CACHE.pop(f"p:{p['slug']}", None)        # show fresh results
            j.state["_cache_cleared"] = True
        out.append({**p, "job": st, "running": bool(j and j.thread.is_alive())})
    return out


@app.route("/api/projects")
def api_projects():
    return jsonify(projects=project_states(), datasets=available_datasets())


@app.route("/api/pick_folder", methods=["POST"])
def api_pick_folder():
    """Open the normal Windows folder dialog on this computer and return the chosen path."""
    result = {}

    def ask():
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            result["path"] = filedialog.askdirectory(title="Choose the folder with the camera trap images")
            root.destroy()
        except Exception as e:  # noqa: BLE001
            result["error"] = str(e)

    t = threading.Thread(target=ask)
    t.start()
    t.join()
    if result.get("error"):
        return jsonify(ok=False, error="Folder dialog not available here - please paste the path instead.")
    return jsonify(ok=bool(result.get("path")), path=result.get("path") or "")


@app.route("/api/scan")
def api_scan():
    folder = request.args.get("path", "").strip().strip('"')
    if not folder or not Path(folder).is_dir():
        return jsonify(ok=False, error="folder not found")
    t = time.time()
    found = jobs.scan_images(folder, limit=2_000_000)
    folders = len({str(Path(p).parent) for p in found})
    return jsonify(ok=True, n_images=len(found), n_folders=folders, seconds=round(time.time() - t, 1),
                   example=found[0] if found else None)


@app.route("/api/projects/new", methods=["POST"])
def api_project_new():
    d = request.get_json(force=True)
    name, folder = (d.get("name") or "").strip(), (d.get("folder") or "").strip().strip('"')
    if not name:
        return jsonify(ok=False, error="please give the project a name"), 400
    if not folder or not Path(folder).is_dir():
        return jsonify(ok=False, error="folder not found"), 400
    info = jobs.create_project(STATE["cfg"], name, folder)
    JOBS[info["slug"]] = jobs.Job(STATE["cfg"], info["slug"]).start()
    return jsonify(ok=True, project=info)


@app.route("/api/projects/<slug>/run", methods=["POST"])
def api_project_run(slug):
    j = JOBS.get(slug)
    if j and j.thread.is_alive():
        return jsonify(ok=False, error="already running"), 400
    if not (jobs.projects_root(STATE["cfg"]) / slug / "project.json").exists():
        abort(404)
    JOBS[slug] = jobs.Job(STATE["cfg"], slug).start()
    return jsonify(ok=True)


@app.route("/api/projects/<slug>/stop", methods=["POST"])
def api_project_stop(slug):
    j = JOBS.get(slug)
    if j:
        j.cancel.set()
    return jsonify(ok=True)


@app.route("/api/export")
def api_export():
    ds = request.args.get("year")
    if ds not in available_years():
        abort(404)
    data = load_year(ds)
    min_conf = float(request.args.get("min_conf") or 0)
    high_conf = float(request.args.get("high_conf") or STATE["cfg"].get("classif_threshold", 0.8))
    labels = sequence_labels(data, min_conf, high_conf)
    with db() as con:
        info = export.run_export(data, ds, STATE["cfg"]["_out"] / "exports", STATE["taxa"], con,
                                 min_conf=min_conf, main_labels=labels)
    return jsonify(ok=True, **info)


@app.route("/api/open_folder", methods=["POST"])
def api_open_folder():
    """Open a folder below output_dir in Windows Explorer."""
    folder = Path(request.get_json(force=True).get("folder", ""))
    out = STATE["cfg"]["_out"].resolve()
    try:
        folder.resolve().relative_to(out)
    except ValueError:
        abort(403)
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(folder))  # noqa: S606 (Windows)
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(folder)])
        return jsonify(ok=True)
    except Exception as e:  # noqa: BLE001
        return jsonify(ok=False, error=str(e))


# --------------------------------------------------------------------------- main
def load_taxa():
    """taxonomy.csv (shipped with the reviewer) + custom_taxa.csv (added in the GUI)."""
    frames = [pd.read_csv(HERE / "taxonomy.csv", dtype=str, encoding="utf-8-sig").assign(custom=False)]
    if STATE["custom_taxa"].exists():
        frames.append(pd.read_csv(STATE["custom_taxa"], dtype=str, encoding="utf-8-sig").assign(custom=True))
    t = pd.concat(frames, ignore_index=True)
    for c in TAXA_FIELDS:
        if c not in t:
            t[c] = ""
    t[TAXA_FIELDS] = t[TAXA_FIELDS].fillna("").apply(lambda col: col.str.strip())
    return [{**{k: r[k] for k in TAXA_FIELDS}, "custom": bool(r["custom"])} for r in t.to_dict("records")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    STATE["cfg"] = cfg
    STATE["db"] = cfg["_out"] / "reviews" / "reviews.sqlite"
    init_db(STATE["db"])
    STATE["custom_taxa"] = cfg["_out"] / "reviews" / "custom_taxa.csv"
    STATE["taxa"] = load_taxa()
    url = f"http://127.0.0.1:{a.port}"
    print(f"Reviewer running at {url}  (Ctrl+C to stop). Reviews: {STATE['db']}")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
