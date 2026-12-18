"""DeepFaune extension: ALL boxes per image + classification of EVERY animal box.

DeepFaune 1.5 (detectTools.Detector.bestBoxDetection) keeps only the best box
and classifies one crop per image. Here we reuse DeepFaune's own detector
(YOLOEnsemble / MDRedwood with the same weights and thresholds), its crop
function and its classifier (+ bird head), but keep every box. Nothing in the
DeepFaune folder is modified.

Credit: DeepFaune (CNRS), Rigoudy et al. 2023, Eur. J. Wildl. Res.,
https://doi.org/10.1007/s10344-023-01742-7 - code CeCILL 2.1, model weights CC BY-SA 4.0.
DeepFaune is imported at run time from its own installation; no DeepFaune code is copied here.
"""
import numpy as np
import torch

DET_CATEGORIES = {0: "animal", 1: "person", 2: "vehicle"}
CAT_IDS = {v: k for k, v in DET_CATEGORIES.items()}
DEFAULT_TEMPERATURE_IMAGE = 1.12  # DeepFaune's temperature for single-image scores
DEFAULT_TEMPERATURE_SEQ = 1.10    # DeepFaune's temperature for sequence-averaged scores


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class MultiBoxDeepFaune:
    def __init__(self, cfg, detectTools, classifTools):
        dev = cfg.get("device", "cpu")
        if dev in (None, "auto"):
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        if cfg.get("torch_threads"):
            torch.set_num_threads(int(cfg["torch_threads"]))

        self.detectTools = detectTools
        self.detector = detectTools.Detector(name=cfg["detector"], device=self.device)
        yolo = self.detector.yolo
        # optional threshold overrides (YOLOEnsemble: A = DF (or MDS if alone), B = MDS)
        if cfg.get("det_conf_df") is not None and hasattr(yolo, "thresA") and cfg["detector"] in ("DF", "DFbsMDS", "DFMDS"):
            yolo.thresA = float(cfg["det_conf_df"])
        if cfg.get("det_conf_md") is not None:
            if cfg["detector"] == "MDS" and hasattr(yolo, "thresA"):
                yolo.thresA = float(cfg["det_conf_md"])
            elif hasattr(yolo, "thresB"):
                yolo.thresB = float(cfg["det_conf_md"])
            elif hasattr(yolo, "thres"):
                yolo.thres = float(cfg["det_conf_md"])

        floor = cfg.get("det_conf_floor", 0.2)
        self.floor = None if floor in (None, "", 0) else float(floor)
        self.name_a = {"MDS": "MDS", "MDR": "MDR"}.get(cfg["detector"], "DF")

        self.with_birds = bool(cfg.get("bird_classification", True))
        if self.with_birds:
            self.classifier = classifTools.ClassifierWithBirds(self.device)
        else:
            self.classifier = classifTools.Classifier(self.device)
        self.animal_classes = list(classifTools.txt_animalclasses["en"])
        self.bird_classes = list(classifTools.txt_birdclasses["en"])
        self.idx_bird = self.animal_classes.index("bird")
        self.embedding_dim = 1024  # ViT-L class token

    # ------------------------------------------------------------------ detection
    def detect(self, imagecv):
        """imagecv: BGR numpy array. Returns list of box dicts.

        Boxes at or above DeepFaune's thresholds have above_threshold=True and are
        exactly what DeepFaune would use. Weaker boxes (down to det_conf_floor) are
        also returned with above_threshold=False, so the empty/animal filter can be
        tuned afterwards without re-running the models.
        """
        yolo = self.detector.yolo
        h, w = imagecv.shape[:2]
        if not hasattr(yolo, "yoloA") or self.floor is None:  # MDR or floor disabled: plain DeepFaune call
            r = yolo(imagecv, device=self.device)[0].cpu().numpy().boxes
            thr = getattr(yolo, "thres", getattr(yolo, "thresA", 0.0))
            return self._boxes(r, w, h, self.name_a, thr)

        # same logic as detectTools.YOLOEnsemble, but run at a low confidence floor
        rA = yolo.yoloA(imagecv, verbose=False, imgsz=yolo.imgszA, conf=min(self.floor, yolo.thresA))[0]
        out = self._boxes(rA.cpu().numpy().boxes, w, h, self.name_a, yolo.thresA)
        strongA = any(d["above_threshold"] for d in out)
        if yolo.yoloB is None or (strongA and yolo.backstop):
            return out
        rB = yolo.yoloB(imagecv, verbose=False, imgsz=yolo.imgszB, conf=min(self.floor, yolo.thresB))[0]
        outB = self._boxes(rB.cpu().numpy().boxes, w, h, "MDS", yolo.thresB)
        if yolo.backstop:
            # DeepFaune would use only B's boxes here; A's weak boxes are kept as below-threshold
            return out + outB
        # ensemble mode: per-category NMS over the boxes above threshold (as DeepFaune), keep weak ones
        allb = out + outB
        strong = [d for d in allb if d["above_threshold"]]
        weak = [d for d in allb if not d["above_threshold"]]
        if strong:
            from torchvision.ops import batched_nms
            bx = torch.tensor([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in strong])
            sc = torch.tensor([d["det_conf"] for d in strong])
            cl = torch.tensor([CAT_IDS[d["det_category"]] for d in strong])
            keep = batched_nms(bx, sc, cl, iou_threshold=0.7).tolist()
            strong = [strong[k] for k in keep]
        return strong + weak

    def _boxes(self, boxes, w, h, source, thr):
        out = []
        if boxes is None or len(boxes.cls) == 0:
            return out
        for k in range(len(boxes.cls)):
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[k]]
            cat = int(boxes.cls[k])
            conf = float(boxes.conf[k])
            out.append(dict(
                det_category=DET_CATEGORIES.get(cat, str(cat)),
                det_conf=conf, det_source=source, above_threshold=bool(conf >= thr),
                x1=x1, y1=y1, x2=x2, y2=y2,
                # normalised MegaDetector-style [x_min, y_min, width, height] (0-1)
                bbox_x=x1 / w, bbox_y=y1 / h, bbox_w=(x2 - x1) / w, bbox_h=(y2 - y1) / h,
            ))
        return out

    def crop(self, imagecv, det):
        box = np.array([det["x1"], det["y1"], det["x2"], det["y2"]], dtype=np.float32)
        return self.detectTools.cropSquareCVtoPIL(imagecv, box)

    # ------------------------------------------------------------- classification
    def classify(self, pil_crops):
        """Return (animal_logits [n,40], bird_logits [n,8] or None, embeddings [n,1024])."""
        batch = torch.cat([self.classifier.preprocessImage(c) for c in pil_crops], dim=0)
        logits, emb = self.classifier.predictOnBatch(batch, withsoftmax=False)
        bird = None
        if self.with_birds:
            bird = self.classifier.predictOnBatchBird(emb, withsoftmax=False)
        return logits, bird, emb


def label_from_logits(animal_logits, bird_logits, animal_classes, bird_classes, threshold,
                      forbidden_idx=(), temperature=DEFAULT_TEMPERATURE_IMAGE):
    """DeepFaune-style decision for one crop (or one averaged set of logits).

    Returns (label, score, top1, top2, top2_score). label = 'undefined' if score < threshold.
    """
    lg = np.array(animal_logits, dtype=np.float64).copy()
    idx = np.arange(len(lg))
    if len(forbidden_idx):
        keep = np.setdiff1d(idx, forbidden_idx)
        lg, idx = lg[keep], idx[keep]
    p = softmax(lg / temperature)
    order = np.argsort(-p)
    best, score = int(idx[order[0]]), float(p[order[0]])
    top1 = animal_classes[best]
    top2 = animal_classes[int(idx[order[1]])] if len(order) > 1 else None
    top2s = float(p[order[1]]) if len(order) > 1 else None
    if bird_logits is not None and top1 == "bird" and score >= threshold:
        pb = softmax(np.array(bird_logits, dtype=np.float64))
        b = int(np.argmax(pb))
        if pb[b] >= threshold:
            top1, score = f"bird {bird_classes[b]}", float(pb[b])
        else:
            top1 = "bird undefined"
    label = top1 if score >= threshold else "undefined"
    return label, score, top1, top2, top2s
