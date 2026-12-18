"""Projects: run the DeepFaune pipeline on a folder from inside the reviewer.

A project lives in <output_dir>/projects/<slug>/ and has the same layout as the main pipeline
output (config.yaml, manifest/, per_folder/, final/, logs/) plus project.json. Running a project
= scan folder -> manifest -> detection + classification per image folder -> aggregate.
Finished image folders are skipped when a run is continued.
"""
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import import_deepfaune, load_config  # noqa: E402

IMG_EXT = (".jpg", ".jpeg")
_MODEL = {"key": None, "model": None}      # loaded models are reused between runs
_MODEL_LOCK = threading.Lock()


def slugify(name):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return s[:60] or "project"


def projects_root(base_cfg):
    p = base_cfg["_out"] / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_projects(base_cfg):
    out = []
    for d in sorted(projects_root(base_cfg).iterdir()):
        pj = d / "project.json"
        if pj.exists():
            try:
                info = json.loads(pj.read_text(encoding="utf-8"))
                info["has_results"] = (d / "final" / f"sequences_{info['slug']}.csv").exists()
                out.append(info)
            except Exception:
                pass
    return out


def scan_images(folder, limit=None):
    """All .jpg/.jpeg files below folder (recursive), sorted."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                found.append(os.path.join(root, f))
                if limit and len(found) >= limit:
                    return found
    return found


def create_project(base_cfg, name, input_folder):
    slug = slugify(name)
    root = projects_root(base_cfg)
    pdir = root / slug
    i = 2
    while (pdir / "project.json").exists():
        pdir = root / f"{slug}_{i}"
        i += 1
    slug = pdir.name
    pdir.mkdir(parents=True)
    # project config = main config with its own output folder
    with open(base_cfg["_config_path"], encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["output_dir"] = str(pdir).replace("\\", "/")
    raw["file_list"] = ""
    with open(pdir / "config.yaml", "w", encoding="utf-8") as f:
        f.write("# Settings used for this reviewer project (copied from the main config.yaml)\n")
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    info = dict(name=name, slug=slug, input_folder=str(input_folder),
                created=time.strftime("%Y-%m-%d %H:%M:%S"), status="created")
    (pdir / "project.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return info


def update_project(pdir, **kw):
    pj = pdir / "project.json"
    info = json.loads(pj.read_text(encoding="utf-8"))
    info.update(kw)
    pj.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return info


class Cancelled(Exception):
    pass


class Job:
    """One project run in a background thread. Poll .state for progress."""

    def __init__(self, base_cfg, slug):
        self.base_cfg = base_cfg
        self.slug = slug
        self.pdir = projects_root(base_cfg) / slug
        self.cancel = threading.Event()
        self.state = dict(slug=slug, status="queued", message="waiting to start", n_total=0, n_done=0,
                          n_folders=0, folders_done=0, current="", started=None, eta_s=None, log=[])
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ---------------------------------------------------------------- helpers
    def _log(self, msg):
        self.state["log"] = (self.state["log"] + [f"{time.strftime('%H:%M:%S')} {msg}"])[-40:]
        self.logger.info(msg)

    def _set(self, **kw):
        self.state.update(kw)

    def start(self):
        self.thread.start()
        return self

    # ---------------------------------------------------------------- the run
    def _run(self):
        cfg = load_config(self.pdir / "config.yaml")
        self.logger = logging.getLogger(f"project.{self.slug}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            fh = logging.FileHandler(cfg["_log_dir"] / "project_run.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(fh)
        info = json.loads((self.pdir / "project.json").read_text(encoding="utf-8"))
        try:
            self._set(status="scanning", message="looking for images ...", started=time.time())
            update_project(self.pdir, status="running")
            import build_manifest
            paths = scan_images(info["input_folder"])
            if not paths:
                raise ValueError(f"no .jpg images found in {info['input_folder']}")
            self._log(f"{len(paths):,} images found in {info['input_folder']}")
            build_manifest.write_manifest(cfg, paths, self.logger, year_override=self.slug,
                                          project_override=info["name"])
            update_project(self.pdir, n_images=len(paths))
            if self.cancel.is_set():
                raise Cancelled()

            # ---- models (loaded once per server session)
            self._set(status="loading", message="loading DeepFaune models (first time ~1 min) ...")
            detectTools, classifTools = import_deepfaune(cfg)
            from df_multibox import MultiBoxDeepFaune
            key = (cfg["detector"], cfg.get("device"), cfg.get("det_conf_df"), cfg.get("det_conf_md"),
                   cfg.get("det_conf_floor"), cfg.get("bird_classification"), cfg.get("weights_dir"))
            with _MODEL_LOCK:
                if _MODEL["key"] != key:
                    _MODEL["model"] = MultiBoxDeepFaune(cfg, detectTools, classifTools)
                    _MODEL["key"] = key
                model = _MODEL["model"]

            # ---- detection + classification, one image folder at a time
            import run_pipeline
            files = pd.read_parquet(cfg["_manifest_dir"] / "files.parquet", columns=["path", "folder_id"])
            folders = pd.read_csv(cfg["_manifest_dir"] / "folders.csv", dtype={"year": str})
            groups = files.groupby("folder_id")["path"].apply(list)
            todo = []
            already = 0
            for _, f in folders.iterrows():
                final = cfg["_folders_dir"] / self.slug / f["folder_id"]
                if (final / "done.json").exists():
                    already += int(f["n_files"])
                else:
                    todo.append(f)
            self._set(status="running", n_total=len(files), n_done=already, n_folders=len(folders),
                      folders_done=len(folders) - len(todo), message="detecting and classifying animals")
            if already:
                self._log(f"continuing: {already:,} images were already processed")
            t_run, n_run = time.time(), 0
            for f in todo:
                if self.cancel.is_set():
                    raise Cancelled()
                final = cfg["_folders_dir"] / self.slug / f["folder_id"]
                tmp = final.with_name(final.name + ".tmp")
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir(parents=True)
                fpaths = groups.get(f["folder_id"], [])
                base_done = self.state["n_done"]
                self._set(current=str(f["folder"]))

                def progress(k, base_done=base_done):
                    if self.cancel.is_set():
                        raise Cancelled()
                    self.state["n_done"] = base_done + k
                    done_now = n_run + k
                    if done_now > 0:
                        rate = done_now / max(1e-6, time.time() - t_run)
                        self.state["eta_s"] = (self.state["n_total"] - self.state["n_done"]) / max(rate, 1e-6)

                st = run_pipeline.process_folder(fpaths, model, cfg, self.logger, tmp, progress=progress)
                st.update(folder=f["folder"], folder_id=f["folder_id"], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
                (tmp / "done.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
                shutil.rmtree(final, ignore_errors=True)
                tmp.rename(final)
                n_run += len(fpaths)
                self.state["n_done"] = base_done + len(fpaths)
                self.state["folders_done"] += 1
                self._log(f"done {f['folder']} ({len(fpaths)} images, {st['n_animal_boxes']} animal boxes)")

            # ---- sequences, labels, tables
            self._set(status="aggregating", message="grouping sequences and writing result tables ...", eta_s=None)
            self.run_aggregate(cfg)
            update_project(self.pdir, status="done", finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            self._set(status="done", message="finished", current="")
            self._log("finished")
        except Cancelled:
            update_project(self.pdir, status="stopped")
            self._set(status="stopped", message="stopped - press Continue to resume where it stopped")
            self._log("stopped by user")
        except Exception as e:  # noqa: BLE001
            update_project(self.pdir, status="error", error=str(e))
            self._set(status="error", message=str(e))
            self._log("ERROR " + str(e))
            self.logger.error(traceback.format_exc())

    def run_aggregate(self, cfg):
        import aggregate
        _, cls = import_deepfaune(cfg)
        A = cls.txt_animalclasses["en"]
        forbidden_idx = [A.index(c) for c in cfg.get("forbidden_classes") or [] if c in A]
        folders = pd.read_csv(cfg["_manifest_dir"] / "folders.csv", dtype={"year": str, "camera_no": "Int64"})
        deps = pd.read_csv(cfg["_manifest_dir"] / "deployments.csv", encoding="utf-8", dtype={"camera_no": "Int64"})
        ok = aggregate.aggregate_years([self.slug], self.slug, cfg, cls, folders, deps, forbidden_idx, self.logger)
        if not ok:
            raise RuntimeError("no results to aggregate")
