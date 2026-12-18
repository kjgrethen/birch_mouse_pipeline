"""Export of a dataset (pipeline year or project): result tables + training annotations.

Written to <output_dir>/exports/<dataset>_<date-time>/ :
  sequences.csv          every sequence: model result + review (verdict, final taxonomy, count);
                         final_box_labels = labels of the kept boxes with MaxN per label
  boxes.csv              the boxes that count (>= min box confidence, or labelled by the reviewer):
                         model label, final label with source, coordinates. Left out (see
                         removed_boxes.csv): boxes deleted by the reviewer; weak boxes of saved sequences
                         that were not labelled / confirmed; 'undefined' boxes in a sequence that has an
                         identified animal ('undefined animal' stays only when it is the sequence's only
                         animal label; in a reviewed sequence such boxes take the reviewer's label)
  removed_boxes.csv      the boxes left out, with the reason (useful as negatives for training)
  annotations_coco.json  training annotations from REVIEWED sequences only (COCO format; boxes in
                         pixels; category = deepest taxonomy level; full taxonomy in each annotation;
                         images of sequences reviewed as empty are included without boxes)
  README.txt             what the columns mean
"""
import json
import time

import numpy as np
import pandas as pd

LEVELS = ["deepfaune_class", "class", "order", "family", "genus", "species"]
REVIEW_TO_LEVEL = {"category": "deepfaune_class", "tax_class": "class", "tax_order": "order", "family": "family",
                   "genus": "genus", "species": "species"}


class Taxonomy:
    def __init__(self, taxa):
        self.rows = taxa

    def _consistent(self, row, sel):
        return all(not v or row.get(k) == v for k, v in sel.items())

    def prefill(self, dfc):
        """DeepFaune class + every lower level with a single possible value (same rule as the GUI)."""
        out = dict.fromkeys(LEVELS, "")
        if not dfc or not any(r["deepfaune_class"] == dfc for r in self.rows):
            if dfc in ("empty", "human", "vehicle"):
                out["deepfaune_class"] = dfc
            return out
        out["deepfaune_class"] = dfc
        for lvl in LEVELS[1:]:
            vals = {r[lvl] for r in self.rows if self._consistent(r, out) and r[lvl]}
            if len(vals) != 1:
                break
            out[lvl] = vals.pop()
        return out


def norm_class(lab):
    if not isinstance(lab, str) or lab in ("", "undefined"):
        return ""
    return "bird" if lab.startswith("bird") else lab


def deepest(lab):
    for lvl in reversed(LEVELS):
        if lab.get(lvl):
            return lab[lvl] if lvl != "genus" or lab.get("species") else lab[lvl] + " sp."
    return ""


def review_label(row, tax=None):
    lab = {lvl: (row.get(col) or "") if isinstance(row.get(col), str) else "" for col, lvl in REVIEW_TO_LEVEL.items()}
    if tax is not None and lab["species"] and not lab["genus"]:      # reviews saved with v1 stored a code
        for t in tax.rows:
            if lab["species"] in (t.get("codes") or "").split(";"):
                lab = {lvl: t.get(lvl, "") for lvl in LEVELS}
                break
    return lab


def run_export(data, ds, out_root, taxa, con, min_conf=0.0, main_labels=None):
    tax = Taxonomy(taxa)
    stamp = time.strftime("%Y%m%d_%H%M")
    out = out_root / f"{ds.replace(':', '_')}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    seq = data["seq"].copy()
    sr = pd.read_sql_query("SELECT * FROM seq_review WHERE year=?", con, params=(ds,))
    br = pd.read_sql_query("SELECT b.* FROM box_review b JOIN seq_review s USING (seq_id) WHERE s.year=?",
                           con, params=(ds,))
    rev = {r["seq_id"]: r for r in sr.to_dict("records")}
    brev = {(r["path"], r["box_key"]): r for r in br.to_dict("records")}

    # ------------------------------------------------------------ sequences
    rows = []
    for i, s in enumerate(seq.to_dict("records")):
        main = main_labels.iloc[i][0] if main_labels is not None else s.get("seq_label")
        model_lab = tax.prefill(norm_class(main))
        r = rev.get(s["seq_id"])
        if r:
            final, source = review_label(r, tax), "reviewer"
            if not any(final.values()) and r.get("verdict") == "correct":
                final, source = model_lab, "model (confirmed)"
        else:
            final, source = model_lab, "model"
        rows.append({
            "seq_id": s["seq_id"], "deployment_name": s.get("deployment_name"), "camera_no": s.get("camera_no"),
            "start": s.get("start"), "end": s.get("end"), "n_images": s.get("n_images"),
            "model_main_label": main, "model_seq_label": s.get("seq_label"), "model_seq_score": s.get("seq_score"),
            "model_species_summary": s.get("species_summary"), "model_maxn": s.get("maxn_animals"),
            "reviewed": bool(r), "verdict": r.get("verdict") if r else None,
            **{f"final_{k}": final[k] for k in LEVELS}, "final_label": deepest(final), "label_source": source,
            "final_count": (r.get("count") if r else s.get("maxn_animals")),
            "uncertain": bool(r.get("uncertain")) if r else None, "note": r.get("note") if r else None,
            "reviewer": r.get("reviewer") if r else None, "reviewed_at": r.get("updated") if r else None,
            "temperature_c": s.get("temperature_c"), "moon_phase": s.get("moon_phase"),
            "serial_number": s.get("serial_number"), "user_label": s.get("user_label"),
        })
    seq_out = pd.DataFrame(rows)
    seq_out.to_csv(out / "sequences.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ boxes
    # Kept boxes -> boxes.csv; boxes left out of the results -> removed_boxes.csv (with the reason).
    #  - deleted by the reviewer                                   -> removed
    #  - weak box (below DeepFaune's threshold): kept only if the reviewer labelled it or marked it
    #    'Real animal'; in a saved sequence it is removed otherwise (unreviewed: not exported at all)
    #  - 'undefined' box: removed if another box of the sequence has an identified animal; otherwise
    #    kept as 'undefined animal' – or, in a reviewed sequence, given the reviewer's sequence label
    img, det = data["img"], data["det"]
    img_by_path = {r["path"]: r for r in img.to_dict("records")}
    seq_final = {r["seq_id"]: (r, {k: r[f"final_{k}"] for k in LEVELS}) for r in rows}
    box_rows, removed_rows = [], []

    def is_animal(lab):
        return bool(lab) and any(lab.values()) and lab.get("deepfaune_class") not in ("empty", "human", "vehicle", "undefined")

    def box_row(b, key, r, final, source, conf):
        im = img_by_path.get(b["path"], {})
        return {
            "seq_id": b.get("seq_id"), "path": b["path"], "box_key": key[1], "det_category": b["det_category"],
            "det_conf": conf, "det_source": b.get("det_source"), "above_threshold": b.get("above_threshold"),
            "model_species": b.get("species"), "model_species_score": b.get("species_score"),
            "model_species_final": b.get("species_final"), "review_action": r.get("action") if r else None,
            **{f"final_{k}": final[k] for k in LEVELS}, "label_source": source,
            "final_label": "undefined animal" if final.get("deepfaune_class") == "undefined" else deepest(final),
            **{k: (r[k] if r and r.get(k) is not None else b[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")},
            "img_w": im.get("img_w"), "img_h": im.get("img_h"),
        }
    undef_lab = dict(dict.fromkeys(LEVELS, ""), deepfaune_class="undefined")

    for sid, g in det.groupby("seq_id", sort=False):
        reviewed = sid in rev
        kept, cands, identified = [], [], False
        for b in g.to_dict("records"):
            key = (b["path"], f"m{b['box_no']}")
            r = brev.pop(key, None)
            conf = b.get("det_conf")
            if r is None and not (conf is not None and conf >= min_conf):
                continue                                            # hidden in the reviewer, never looked at
            action = r.get("action") if r else None
            rl = review_label(r, tax) if r else None
            if action == "deleted":
                removed_rows.append({**box_row(b, key, r, rl or dict.fromkeys(LEVELS, ""), "reviewer", conf),
                                     "reason": "deleted by reviewer"})
                continue
            if rl and any(rl.values()):
                kept.append(box_row(b, key, r, rl, "reviewer", conf))
                identified |= is_animal(rl)
                continue
            if b["det_category"] in ("person", "vehicle"):
                kept.append(box_row(b, key, r, tax.prefill("human" if b["det_category"] == "person" else "vehicle"),
                                    "model", conf))
                continue
            if not b.get("above_threshold"):
                if action == "confirmed":
                    cands.append((b, key, r, conf))
                elif reviewed:
                    removed_rows.append({**box_row(b, key, r, dict.fromkeys(LEVELS, ""), "model", conf),
                                         "reason": "weak box, not labelled or confirmed"})
                continue
            m = norm_class(b.get("species_final"))
            if m:
                kept.append(box_row(b, key, r, tax.prefill(m), "model", conf))
                identified = True
            else:
                cands.append((b, key, r, conf))
        srow, sfinal = seq_final.get(sid, (None, None))
        for b, key, r, conf in cands:
            if identified:
                removed_rows.append({**box_row(b, key, r, undef_lab, "model", conf),
                                     "reason": "undefined, sequence has an identified animal"})
            elif reviewed and sfinal and is_animal(sfinal):
                kept.append(box_row(b, key, r, sfinal, "reviewer (sequence label)", conf))
            else:
                kept.append(box_row(b, key, r, undef_lab, "model", conf))
        box_rows.extend(kept)
    for (path, key), r in brev.items():     # boxes added by the reviewer (drawing boxes: next version)
        if r.get("action") == "deleted":
            continue
        rl = review_label(r, tax)
        im = img_by_path.get(path, {})
        box_rows.append({"seq_id": r["seq_id"], "path": path, "box_key": key, "det_category": "animal",
                         "det_source": "manual", "review_action": r.get("action"),
                         **{f"final_{k}": rl[k] for k in LEVELS}, "final_label": deepest(rl), "label_source": "reviewer",
                         "bbox_x": r["bbox_x"], "bbox_y": r["bbox_y"], "bbox_w": r["bbox_w"], "bbox_h": r["bbox_h"],
                         "img_w": im.get("img_w"), "img_h": im.get("img_h")})
    boxes = pd.DataFrame(box_rows)
    boxes.to_csv(out / "boxes.csv", index=False, encoding="utf-8-sig")
    removed = pd.DataFrame(removed_rows)
    removed.to_csv(out / "removed_boxes.csv", index=False, encoding="utf-8-sig")

    # final box labels per sequence: 'Meles meles (1)' = most boxes of that label on one image (MaxN)
    if len(boxes):
        mx = (boxes[boxes["final_label"].fillna("") != ""].groupby(["seq_id", "final_label", "path"]).size()
              .groupby(level=[0, 1]).max())
        summ = {sid: "; ".join(f"{lab} ({n})" for (_, lab), n in grp.sort_values(ascending=False).items())
                for sid, grp in mx.groupby(level=0)}
        seq_out["final_box_labels"] = seq_out["seq_id"].map(summ)
        seq_out.to_csv(out / "sequences.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ COCO (reviewed sequences only)
    reviewed_ids = set(rev)
    coco = {"info": {"description": f"Camera-trap annotations from the sequence reviewer ({ds})",
                     "date_created": time.strftime("%Y-%m-%d %H:%M:%S")},
            "images": [], "annotations": [], "categories": []}
    cat_ids = {}
    img_ids = {}
    rimg = img[img["seq_id"].isin(reviewed_ids)]
    for im in rimg.to_dict("records"):
        img_ids[im["path"]] = len(img_ids) + 1
        coco["images"].append({"id": img_ids[im["path"]], "file_name": im["path"], "width": im.get("img_w"),
                               "height": im.get("img_h"), "seq_id": im["seq_id"],
                               "datetime": str(im.get("camera_datetime"))})
    if len(boxes):
        rb = boxes[boxes["seq_id"].isin(reviewed_ids)
                   & (boxes["final_label"].fillna("") != "") & ~boxes["final_deepfaune_class"].isin(["empty"])]
        for b in rb.to_dict("records"):
            if b["path"] not in img_ids:
                continue
            name = b["final_label"]
            if name not in cat_ids:
                cat_ids[name] = len(cat_ids) + 1
                coco["categories"].append({"id": cat_ids[name], "name": name,
                                           **{k: b[f"final_{k}"] for k in LEVELS}})
            W, H = b.get("img_w") or 0, b.get("img_h") or 0
            x, y, w, h = (float(b["bbox_x"]) * W, float(b["bbox_y"]) * H, float(b["bbox_w"]) * W, float(b["bbox_h"]) * H)
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_ids[b["path"]],
                                        "category_id": cat_ids[name], "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                                        "area": round(w * h, 1), "iscrowd": 0, "label_source": b["label_source"],
                                        **{k: b[f"final_{k}"] for k in LEVELS}})

    def _clean(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        return str(o)
    (out / "annotations_coco.json").write_text(json.dumps(coco, default=_clean, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    (out / "README.txt").write_text(__doc__ + f"\nDataset: {ds}\nMinimum box confidence used: {min_conf}\n"
                                    "final_* columns: reviewer label if given, otherwise the model label "
                                    "(label_source says which).\n", encoding="utf-8")
    return dict(folder=str(out), n_sequences=len(seq_out), n_reviewed=int(seq_out["reviewed"].sum()),
                n_boxes=len(boxes), n_removed=len(removed), n_coco_images=len(coco["images"]), n_coco_annotations=len(coco["annotations"]))
