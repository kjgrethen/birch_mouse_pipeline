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
    """Read the settings. Without --config, a personal config.local.yaml (not in git: local install
    paths) is used if it exists, otherwise the shared template config.yaml."""
    if path:
        path = Path(path)
    else:
        path = HERE / "config.local.yaml"
        if not path.exists():
            path = HERE / "config.yaml"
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


class SpeciesLookup:
    """Species abbreviations from species_helper.csv (Abbreviation, Full_latin, Common_name,
    Deepfaune_Category, Notes). Matching is case-insensitive (AVES = Aves)."""

    def __init__(self, path):
        import pandas as pd
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        self.rows = {r["Abbreviation"].strip().lower(): r for _, r in df.iterrows() if r["Abbreviation"].strip()}

    def get(self, token):
        return self.rows.get(token.lower())


# modifiers seen in the manual file names
_COUNT_PREFIX = re.compile(r"^(\d+)x(.+)$")            # 2xApodemus
_COUNT_SUFFIX = re.compile(r"^(.+?)x(\d+)$")           # Aindx2
_COUNT_ALONE = re.compile(r"^x?(\d+)x?$", re.I)        # _x2_  (count for the previous code)
_UNCERTAIN_SUFFIX = re.compile(r"^(.+?)(SPG|X)$", re.I)  # MminX, SminSPG  (X / SPG = uncertain)
_CODE_LIKE = re.compile(r"^[A-Z][a-z]{3}$")            # looks like a 4-letter code (for 'unmatched')


def parse_manual_label(fname, lookup=None):
    """Parse a file name. Returns a dict:
    renamed (bool: not an original RCNX####/IMG_#### name), label_raw, species (codes as in the
    helper, ';'-joined), count, uncertain, latin, common, df_category, unmatched (code-like tokens
    not found in the helper)."""
    out = dict(renamed=False, label_raw=None, species=None, count=None, uncertain=None,
               latin=None, common=None, df_category=None, unmatched=None)
    if ORIGINAL_NAME_RE.match(fname):
        return out
    out["renamed"] = True
    stem = re.sub(r"\.jpe?g$", "", fname, flags=re.IGNORECASE)
    raw = re.sub(r"__+", "_", FRAME_RE.sub("", stem)).strip("_ ")
    out["label_raw"] = raw or None
    if lookup is None:
        return out
    found, unmatched, uncertain, count = [], [], False, 1
    for tok in re.split(r"[_\s\-]+", raw):
        tok = re.sub(r"\d{3,}$", "", tok)          # IMG_Sbet3404 -> Sbet
        if not tok:
            continue
        if tok.upper() in ("SPG", "X") and found:   # Merm_spg -> uncertain
            uncertain = True
            continue
        m = _COUNT_ALONE.match(tok)
        if m and found:
            count = max(count, int(m.group(1)))
            continue
        n = 1
        m = _COUNT_PREFIX.match(tok) or None
        if m:
            n, tok = int(m.group(1)), m.group(2)
        m = _COUNT_SUFFIX.match(tok)
        if m and lookup.get(m.group(1)) is not None:
            tok, n = m.group(1), int(m.group(2))
        unc = False
        if lookup.get(tok) is None:
            m = _UNCERTAIN_SUFFIX.match(tok)
            if m and lookup.get(m.group(1)) is not None:
                tok, unc = m.group(1), True
        row = lookup.get(tok)
        if row is not None:
            found.append(row)
            uncertain |= unc
            count = max(count, n)
        elif _CODE_LIKE.match(tok):
            unmatched.append(tok)
    if found:
        uniq = list({r["Abbreviation"]: r for r in found}.values())
        out.update(
            species=";".join(r["Abbreviation"] for r in uniq),
            count=count,
            uncertain=uncertain,
            latin=";".join(dict.fromkeys(r["Full_latin"] for r in uniq if r["Full_latin"])) or None,
            common=";".join(dict.fromkeys(r["Common_name"] for r in uniq if r["Common_name"])) or None,
            df_category=";".join(dict.fromkeys(r["Deepfaune_Category"] for r in uniq
                                               if r["Deepfaune_Category"])) or None,
        )
    out["unmatched"] = ";".join(unmatched) or None
    return out


def parse_image_path(path, lookup=None):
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
    lab = parse_manual_label(fname, lookup)
    return dict(
        folder=folder,
        year=year,
        project=project,
        deployment_dir=deployment_dir,
        deployment_name=deployment_name,
        camera_no=camera_no,
        filename=fname,
        renamed_copy=lab["renamed"],
        manual_label_raw=lab["label_raw"],
        manual_species=lab["species"],
    )


def load_species_lookup(cfg):
    p = cfg.get("species_helper")
    return SpeciesLookup(p) if p and Path(p).exists() else None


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
