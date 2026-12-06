# -*- coding: utf-8 -*-
"""Perception = OWLv2 zero-shot detection (GPU) + reference-image outline (CPU).

* OWLv2 (google/owlv2-base-patch16-ensemble) names the object from a text vocabulary and
  gives a confidence.  No training, so new object names can be added as text.
* A reference image of the empty table (the same idea as a reference photo on the real
  bench) gives a precise outline inside the OWLv2 box: centre, orientation, width.

Nothing here reads simulator ground truth.
"""
import math

import numpy as np

from . import catalog, scene

MODEL_ID = "google/owlv2-base-patch16-ensemble"
IMG = 960            # top-camera render size = OWLv2 input size (no resampling)
DIFF_THR = 32        # reference-difference threshold (0-255, max over RGB)


class TopCamera:
    """Pinhole model of scene.CAMERAS['top'] (looking straight down, image up = +x)."""

    def __init__(self, w=IMG, h=IMG):
        c = scene.CAMERAS["top"]
        self.pos = np.array(c["pos"], float)
        self.w, self.h = w, h
        self.f = (h / 2.0) / math.tan(math.radians(c["fovy"]) / 2.0)

    def pix_to_table(self, u, v, z=0.0):
        dd = self.pos[2] - z
        xc = (u - self.w / 2.0) * dd / self.f
        yc = (self.h / 2.0 - v) * dd / self.f
        return float(self.pos[0] + yc), float(self.pos[1] - xc)

    def table_to_pix(self, x, y, z=0.0):
        dd = self.pos[2] - z
        return (self.w / 2.0 - (y - self.pos[1]) * self.f / dd,
                self.h / 2.0 - (x - self.pos[0]) * self.f / dd)

    def m_per_px(self, z=0.0):
        return (self.pos[2] - z) / self.f


def vocabulary(task):
    """(class name, prompts) for every object the task may meet, including unseen object models."""
    kind = "rigid" if task == "A" else "soft"
    return [(n, catalog.spec(n)["prompts"]) for n in catalog.names(kind=kind)]


class Owl:
    def __init__(self, device="cuda", model_id=MODEL_ID, revision=None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.device = device
        self.proc = Owlv2Processor.from_pretrained(model_id, revision=revision)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, revision=revision).to(device).eval()
        self.bank = None          # exemplar query embeddings (see ExemplarBank)

    def image_features(self, img):
        """Boxes (N,4 cxcywh in [0,1]), raw class embeddings (N,D) and the features needed for logits."""
        torch = self.torch
        with torch.no_grad():
            pix = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.device)
            fmap = self.model.image_embedder(pixel_values=pix)[0]
            b, h, w, d = fmap.shape
            feats = fmap.reshape(b, h * w, d)
            boxes = self.model.box_predictor(feats, fmap)
            _, cls_emb = self.model.class_predictor(feats)
        return boxes[0].float().cpu().numpy(), cls_emb[0].float().cpu().numpy(), feats

    def exemplar_logits(self, feats, queries):
        torch = self.torch
        with torch.no_grad():
            q = torch.tensor(queries, dtype=feats.dtype, device=self.device)[None]
            mask = torch.ones((1, q.shape[1]), dtype=torch.bool, device=self.device)
            logits, _ = self.model.class_predictor(feats, q, mask)
        return logits[0].float().cpu().numpy()

    def __call__(self, img, prompts):
        torch = self.torch
        with torch.no_grad():
            inputs = self.proc(text=[prompts], images=img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**inputs)
        logits = out.logits[0].float().cpu().numpy()        # (boxes, queries)
        boxes = out.pred_boxes[0].float().cpu().numpy()     # (boxes, 4) cx, cy, w, h in [0, 1]
        return logits, boxes


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _iou(a, b):
    """a, b: (cx, cy, w, h) in pixels."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)


def _largest_blob(m):
    """Drop isolated pixels and keep the largest connected region.

    On the sharp red/white table cloth a few single pixels at checker edges differ from the
    empty-table photo when an object is present (shadow-map aliasing); a min/max box over all
    changed pixels then became up to 8x too large and the classifier saw mostly cloth (found
    after the first full test run; see the report)."""
    from scipy import ndimage
    m = ndimage.binary_opening(m, structure=np.ones((3, 3), bool))
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def mask_box(img, ref):
    """Bounding box (cx, cy, w, h) of the largest region that differs from the empty-table image."""
    a, b = img.astype(np.int32), ref.astype(np.int32)
    diff = np.abs(a - b).max(axis=2)
    sa, sb = a.sum(2) + 1, b.sum(2) + 1
    chroma = np.abs(a / sa[..., None] - b / sb[..., None]).max(axis=2)
    m = _largest_blob((diff > DIFF_THR) & ~((sa < sb * 0.95) & (chroma < 0.025)))
    vs, us = np.nonzero(m)
    if len(us) < 12:
        return None
    x0, x1, y0, y1 = us.min(), us.max(), vs.min(), vs.max()
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0, float(x1 - x0 + 1), float(y1 - y0 + 1))


class ExemplarBank:
    """Few-shot OWLv2: each object model is registered with a few photos (no training).

    For each photo the object box comes from the difference to the empty-table photo; the
    OWLv2 box with the best overlap gives a class embedding.  The mean embedding per object
    is used as the query instead of a text prompt."""

    def __init__(self, names=None, queries=None, embs=None, labels=None):
        self.names = list(names or [])
        self.queries = None if queries is None else np.asarray(queries, np.float32)
        self.embs = None if embs is None else np.asarray(embs, np.float32)      # every registered photo
        self.labels = list(labels or [])

    @staticmethod
    def build(owl, photos):
        """photos: list of (name, img, ref)."""
        acc, used = {}, {}
        for name, img, ref in photos:
            mb = mask_box(img, ref)
            if mb is None:
                continue
            boxes, emb, _ = owl.image_features(img)
            H, W = img.shape[:2]
            ious = [_iou(mb, (bx[0] * W, bx[1] * H, bx[2] * W, bx[3] * H)) for bx in boxes]
            k = int(np.argmax(ious))
            if ious[k] < 0.3:
                continue
            e = emb[k] / (np.linalg.norm(emb[k]) + 1e-6)
            acc.setdefault(name, []).append(e)
            used[name] = used.get(name, 0) + 1
        names = sorted(acc)
        q = np.stack([np.mean(acc[n], axis=0) for n in names])
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-6
        embs = np.stack([e for n in names for e in acc[n]])
        labels = [n for n in names for _ in acc[n]]
        return ExemplarBank(names, q, embs, labels), used

    def save(self, path):
        np.savez(path, names=np.array(self.names), queries=self.queries, embs=self.embs, labels=np.array(self.labels))

    @staticmethod
    def load(path):
        z = np.load(path)
        return ExemplarBank([str(n) for n in z["names"]], z["queries"], z["embs"], [str(x) for x in z["labels"]])


SIM_TEMP = 0.02


def detect_region(owl, img, ref, task, cam=None):
    """Region from the empty-table difference; OWLv2 box embedding classified by the nearest
    registered photo (cosine similarity).  det_score = best similarity (unknown things score low)."""
    cam = cam or TopCamera(img.shape[1], img.shape[0])
    mb = mask_box(img, ref)
    if mb is None:
        return {"found": False}
    x, y = cam.pix_to_table(mb[0], mb[1])
    r, deg = catalog.to_polar(x, y)
    if not (0.08 <= r <= 0.29 and abs(deg) <= 56.0):
        return {"found": False}
    boxes, emb, _ = owl.image_features(img)
    H, W = img.shape[:2]
    ious = [_iou(mb, (bx[0] * W, bx[1] * H, bx[2] * W, bx[3] * H)) for bx in boxes]
    k = int(np.argmax(ious))
    if ious[k] < 0.3:
        return {"found": False}
    e = emb[k] / (np.linalg.norm(emb[k]) + 1e-6)
    names = [n for n, _ in vocabulary(task)]
    bank = owl.bank
    sims = bank.embs @ e
    best = {n: max([float(sims[i]) for i, l in enumerate(bank.labels) if l == n] or [-1.0]) for n in names}
    v = np.array([best[n] for n in names])
    z = np.exp((v - v.max()) / SIM_TEMP)
    p = z / z.sum()
    order = np.argsort(-p)
    return {
        "found": True,
        "det_score": round(float(v.max()), 6),
        "class": names[int(order[0])],
        "class2": names[int(order[1])] if len(names) > 1 else None,
        "probs": {names[i]: round(float(p[i]), 6) for i in range(len(names))},
        "margin": round(float(p[order[0]] - (p[order[1]] if len(names) > 1 else 0.0)), 6),
        "food_prob": round(float(sum(p[i] for i in range(len(names)) if catalog.spec(names[i])["food"])), 6),
        "box_px": [round(float(v_), 2) for v_ in mb],
        "iou": round(float(ious[k]), 4),
    }


def detect(owl, img, task, cam=None, mode="exemplar"):
    """Best OWLv2 box inside the pick region.  Returns a dict of plain numbers (no arrays).

    mode = "text"     : zero-shot text prompts (catalog prompts)
    mode = "exemplar" : registered example photos (owl.bank)"""
    cam = cam or TopCamera(img.shape[1], img.shape[0])
    vocab = vocabulary(task)
    if mode == "exemplar":
        names_all = [n for n, _ in vocab]
        idx = [owl.bank.names.index(n) for n in names_all]
        boxes, _, feats = owl.image_features(img)
        cl = owl.exemplar_logits(feats, owl.bank.queries[idx]).astype(np.float64)
        nb, nc = cl.shape[0], len(vocab)
    else:
        prompts, owner = [], []
        for ci, (_, ps) in enumerate(vocab):
            for p in ps:
                prompts.append(p)
                owner.append(ci)
        logits, boxes = owl(img, prompts)
        nb, nc = logits.shape[0], len(vocab)
        cl = np.full((nb, nc), -1e9, dtype=np.float64)
        for q, ci in enumerate(owner):
            cl[:, ci] = np.maximum(cl[:, ci], logits[:, q])
    sc = _sigmoid(cl)
    best, best_s = None, -1.0
    for i in range(nb):
        cx, cy, bw, bh = boxes[i]
        x, y = cam.pix_to_table(cx * img.shape[1], cy * img.shape[0])
        r, deg = catalog.to_polar(x, y)
        size_m = max(bw * img.shape[1], bh * img.shape[0]) * cam.m_per_px()
        if not (0.08 <= r <= 0.29 and abs(deg) <= 53.0 and size_m <= 0.14):
            continue
        s = float(sc[i].max())
        if s > best_s:
            best, best_s = i, s
    if best is None:
        return {"found": False}
    s = sc[best]
    p = s / s.sum()
    order = np.argsort(-p)
    names = [n for n, _ in vocab]
    cx, cy, bw, bh = boxes[best]
    return {
        "found": True,
        "det_score": round(float(s.max()), 6),
        "class": names[int(order[0])],
        "class2": names[int(order[1])] if nc > 1 else None,
        "probs": {names[k]: round(float(p[k]), 6) for k in range(nc)},
        "margin": round(float(p[order[0]] - (p[order[1]] if nc > 1 else 0.0)), 6),
        "food_prob": round(float(sum(p[k] for k in range(nc) if catalog.spec(names[k])["food"])), 6),
        "box_px": [round(float(v), 2) for v in (cx * img.shape[1], cy * img.shape[0], bw * img.shape[1], bh * img.shape[0])],
    }


def outline(img, ref, box_px, cam=None, z=0.0, expand=1.35):
    """Object outline inside (an expanded) OWLv2 box from the difference to the empty-table image."""
    cam = cam or TopCamera(img.shape[1], img.shape[0])
    cx, cy, bw, bh = box_px
    hw, hh = bw * expand / 2.0 + 6, bh * expand / 2.0 + 6
    x0, x1 = int(max(0, cx - hw)), int(min(img.shape[1], cx + hw))
    y0, y1 = int(max(0, cy - hh)), int(min(img.shape[0], cy + hh))
    a = img[y0:y1, x0:x1].astype(np.int32)
    b = ref[y0:y1, x0:x1].astype(np.int32)
    diff = np.abs(a - b).max(axis=2)
    # drop pure shadows: darker but same chromaticity as the table
    sa, sb = a.sum(2) + 1, b.sum(2) + 1
    chroma = np.abs(a / sa[..., None] - b / sb[..., None]).max(axis=2)
    shadow = (sa < sb * 0.95) & (chroma < 0.025)
    mask = _largest_blob((diff > DIFF_THR) & ~shadow)
    vs, us = np.nonzero(mask)
    if len(us) < 12:
        return None
    u = us + x0
    v = vs + y0
    mu, mv = float(u.mean()), float(v.mean())
    cov = np.cov(np.stack([u - mu, v - mv]))
    ev, evec = np.linalg.eigh(cov)
    major = evec[:, 1]
    minor = evec[:, 0]
    pm = (u - mu) * major[0] + (v - mv) * major[1]
    pn = (u - mu) * minor[0] + (v - mv) * minor[1]
    mpp = cam.m_per_px(z)
    x, y = cam.pix_to_table(mu, mv, z)
    yaw_major = math.atan2(-major[0], -major[1])
    return {
        "x": round(x, 6), "y": round(y, 6),
        "yaw_major": round(yaw_major, 6),
        "len_major": round(float(pm.max() - pm.min() + 1) * mpp, 6),
        "len_minor": round(float(pn.max() - pn.min() + 1) * mpp, 6),
        "elong": round(float(math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))), 4),
        "n_px": int(len(u)),
    }


def request_from(det, out):
    """Grasp request for the planner / policy from perception only (class priors for height & compliance)."""
    sp = catalog.spec(det["class"])
    g = sp["grasp"]
    jaw = out["yaw_major"] + math.pi / 2.0          # close across the short side
    return {"x": out["x"], "y": out["y"], "yaw": jaw, "width": max(out["len_minor"], 0.004),
            "height": g["height"], "period_deg": 180.0 if out["elong"] > 1.25 else float(g["period_deg"]),
            "soft": sp["kind"] == "soft", "squeeze": g.get("squeeze", catalog.SOFT_SQUEEZE_DEFAULT),
            "class": det["class"]}


# ---------------------------------------------------------------------------
# Small CNN on the reference-difference crop (trained on ROCm, scripts/train_classifier.py)
# ---------------------------------------------------------------------------
CROP = 96
CLASSES = [n for n in catalog.names()]          # 12 object models (train + unseen)


def crop_around(img, box_px, out=CROP, scale=1.6):
    cx, cy, bw, bh = box_px
    half = max(24.0, min(110.0, max(bw, bh) * scale / 2.0))
    x0, x1 = int(round(cx - half)), int(round(cx + half))
    y0, y1 = int(round(cy - half)), int(round(cy + half))
    H, W = img.shape[:2]
    pad = np.zeros((y1 - y0, x1 - x0, 3), dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    from PIL import Image
    return np.asarray(Image.fromarray(pad).resize((out, out), Image.BILINEAR))


def make_cropnet(n_classes=len(CLASSES)):
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                             nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(0.2), nn.Linear(128, n_classes))


class CropClassifier:
    def __init__(self, path, device="cuda"):
        import torch
        self.torch = torch
        self.device = device
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.classes = ck["classes"]
        self.net = make_cropnet(len(self.classes))
        self.net.load_state_dict(ck["state_dict"])
        self.net.to(device).eval()

    def probs(self, crop):
        torch = self.torch
        x = torch.tensor(crop, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        with torch.no_grad():
            logit = self.net(x.to(self.device))[0].float().cpu().numpy()
        return logit


def detect_cnn(clf, img, ref, task, cam=None):
    """Region from the empty-table difference; object named by the crop classifier (task vocabulary)."""
    cam = cam or TopCamera(img.shape[1], img.shape[0])
    mb = mask_box(img, ref)
    if mb is None:
        return {"found": False}
    x, y = cam.pix_to_table(mb[0], mb[1])
    r, deg = catalog.to_polar(x, y)
    if not (0.08 <= r <= 0.29 and abs(deg) <= 56.0):
        return {"found": False}
    logit = clf.probs(crop_around(img, mb))
    names = [n for n, _ in vocabulary(task)]
    idx = [clf.classes.index(n) for n in names]
    v = logit[idx].astype(np.float64)
    z = np.exp(v - v.max())
    p = z / z.sum()
    order = np.argsort(-p)
    return {
        "found": True,
        "det_score": round(float(p[order[0]]), 6),
        "class": names[int(order[0])],
        "class2": names[int(order[1])],
        "probs": {names[i]: round(float(p[i]), 6) for i in range(len(names))},
        "margin": round(float(p[order[0]] - p[order[1]]), 6),
        "food_prob": round(float(sum(p[i] for i in range(len(names)) if catalog.spec(names[i])["food"])), 6),
        "box_px": [round(float(v_), 2) for v_ in mb],
    }
