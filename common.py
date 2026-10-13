"""Shared helpers: config loading, DeepFaune import path, path parsing."""
import hashlib
import logging
import os
import re
import sys
from pathlib import Path, PureWindowsPath

import yaml

HERE = Path(__file__).resolve().parent


def load_config(path=None):
    path = Path(path) if path else HERE / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(cfg["output_dir"])
    cfg["_out"] = out
    cfg["_manifest_dir"] = out / "manifest"
    cfg["_folders_dir"] = out / "per_folder"
    cfg["_final_dir"] = out / "final"
    cfg["_log_dir"] = out / "logs"
    for k in ("_manifest_dir", "_folders_dir", "_final_dir", "_log_dir"):
        cfg[k].mkdir(parents=True, exist_ok=True)
    return cfg


def setup_logging(cfg, name):
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(cfg["_log_dir"] / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)
    return log


def remap(path, cfg):
    for old, new in (cfg.get("path_remap") or {}).items():
        if path.startswith(old):
            path = new + path[len(old):]
            break
    if os.sep == "/":  # only relevant when testing on Linux/macOS
        path = path.replace("\\", "/")
    return path


# ----------------------------------------------------------------------------
# Path parsing  (Z:\<year>\<project>\...\<deployment>\[DCIM\]<100RECNX>\[sub]\file)
# ----------------------------------------------------------------------------
CARD_DIR_RE = re.compile(r"^(\d{3}RECNX.*|DCIM)$", re.IGNORECASE)
CAMERA_RE = re.compile(r"kamera\s*_?(\d+)", re.IGNORECASE)
# Original camera file names: RCNX0001.JPG / IMG_0001.JPG. Anything else is a renamed
# copy made during manual review (e.g. Nørresø_RCNX0002_Microtus.JPG, RCNX0003_2xApodemus.jpg,
# EgtvedÅ_13_1_Aind_RCNX0571.jpg, IMG_Sbet3404.JPG) or a non-camera picture (Oversigtskort.jpg).
ORIGINAL_NAME_RE = re.compile(r"^(RCNX|IMG_)\d{4}\.jpe?g$", re.IGNORECASE)
FRAME_RE = re.compile(r"(RCNX|IMG)_?(\d{4})(?!\d)", re.IGNORECASE)
# species-like tokens: 4-letter codes (Sbet, Aind, Mgla, AVES) with optional 2x/X/x2, or genus names
SPECIES_TOKEN_RE = re.compile(
    r"(?<![A-Za-z\u00c0-\u00ff])(\d+x)?([A-Z][a-z]{3}|AVES|Microtus|Apodemus|Sorex|Rattus|Rana sp|Rana)"
    r"(X)?(x\d+)?(?![a-z\u00c0-\u00ff])")


def parse_manual_label(fname):
    """Return (is_renamed_copy, label_raw, species_codes) from a file name."""
    if ORIGINAL_NAME_RE.match(fname):
        return False, None, None
    stem = re.sub(r"\.jpe?g$", "", fname, flags=re.IGNORECASE)
    raw = FRAME_RE.sub("", stem).strip("_ ")
    raw = re.sub(r"__+", "_", raw)
    codes = []
    for m in SPECIES_TOKEN_RE.finditer(stem.replace("RCNX", "_").replace("IMG", "_")):
        n = (m.group(1) or "").rstrip("x") or (m.group(4) or "").lstrip("x")
        codes.append(m.group(2) + ("?" if m.group(3) else "") + (f"x{n}" if n else ""))
    return True, raw or None, ";".join(dict.fromkeys(codes)) or None


def parse_image_path(path):
    """Return dict with year/project/deployment/camera info for one image path."""
    p = PureWindowsPath(path)
    parts = p.parts  # ('Z:\\', '2023', 'NOVANA', ...)
    folder = str(p.parent)
    year = parts[1] if len(parts) > 1 else ""
    project = parts[2] if len(parts) > 3 else ""
    # deployment folder = first ancestor of the image that is not a card folder
    # (100RECNX, 101RECNX_OK, DCIM) and not a known sub-folder below it
    anc = list(p.parent.parts)
    i = len(anc) - 1
    # step up over sub-folders below a card dir (e.g. ...\100RECNX\Sol)
    for j in range(len(anc) - 1, 1, -1):
        if CARD_DIR_RE.match(anc[j]):
            i = j
            break
    while i > 1 and CARD_DIR_RE.match(anc[i]):
        i -= 1
    deployment_dir = str(PureWindowsPath(*anc[: i + 1]))
    deployment_name = anc[i]
    m = CAMERA_RE.search(deployment_name)
    camera_no = int(m.group(1)) if m else None
    fname = p.name
    renamed, label_raw, codes = parse_manual_label(fname)
    return dict(
        folder=folder,
        year=year,
        project=project,
        deployment_dir=deployment_dir,
        deployment_name=deployment_name,
        camera_no=camera_no,
        filename=fname,
        renamed_copy=renamed,
        manual_label_raw=label_raw,
        manual_species=codes,
    )


def folder_id(folder, year):
    h = hashlib.sha1(folder.encode("utf-8")).hexdigest()[:10]
    return f"{year}_{h}"


# ----------------------------------------------------------------------------
# DeepFaune import
# ----------------------------------------------------------------------------
def import_deepfaune(cfg):
    """Put DeepFaune on sys.path and point it to the weights; return modules."""
    dfdir = str(Path(cfg["deepfaune_dir"]).resolve())
    if dfdir not in sys.path:
        sys.path.insert(0, dfdir)
    import detectTools
    import classifTools

    wdir = cfg.get("weights_dir") or ""
    if wdir:
        # DeepFaune reads these module-level paths when the models are built,
        # so overriding them here is enough - no change to DeepFaune files.
        for mod, attr in [
            (detectTools, "DFYOLO_WEIGHTS"),
            (detectTools, "MDSYOLO_WEIGHTS"),
            (detectTools, "MDRYOLO_WEIGHTS"),
            (classifTools, "DFVIT_WEIGHTS"),
            (classifTools, "DFBIRD_WEIGHTS"),
        ]:
            setattr(mod, attr, os.path.join(wdir, os.path.basename(getattr(mod, attr))))
    return detectTools, classifTools
