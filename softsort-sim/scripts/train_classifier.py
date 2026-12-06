# -*- coding: utf-8 -*-
"""Train the crop classifier on ROCm and compare it with OWLv2 on the same held-out photos.

  python3 scripts/train_classifier.py OUT_DIR [n_train_per_class]

Training photos: seeds 320000+, wood table or one of 8 flat-colour tables (domain randomisation).
The red-and-white table cloth is NOT used for training, so the cloth column is an honest
out-of-distribution test.  Held-out photos: the same seeds as scripts/build_exemplars.py (310000+).
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from softsort import catalog, perception
from softsort.env import Env

_REF = {}


def ref(task, table):
    if (task, table) not in _REF:
        e = Env(task, None, 0, 0, 0, table=table)
        _REF[(task, table)] = e.render("top", perception.IMG, perception.IMG)
        e.close()
    return _REF[(task, table)]


def shot(args):
    obj, seed, table, wide = args
    sp = catalog.spec(obj)
    task = "A" if sp["kind"] == "rigid" else "B"
    rng = np.random.default_rng(seed)
    if wide and rng.uniform() < 0.3:
        band = catalog.SHIFT_BANDS[int(rng.integers(len(catalog.SHIFT_BANDS)))]
        r, dg = float(rng.uniform(*band["r"])), float(rng.uniform(*band["deg"]))
    else:
        r, dg = float(rng.uniform(*catalog.FAN["r"])), float(rng.uniform(*catalog.FAN["deg"]))
    yaw = float(rng.uniform(-math.pi, math.pi))
    x, y = catalog.polar(r, dg)
    env = Env(task, obj, x, y, yaw, table=table)
    img = env.render("top", perception.IMG, perception.IMG)
    env.close()
    mb = perception.mask_box(img, ref(task, table))
    if mb is None:
        return None
    return perception.crop_around(img, mb), perception.CLASSES.index(obj), table


def build(jobs, workers=8):
    with mp.get_context("fork").Pool(workers) as pool:
        res = [r for r in pool.map(shot, jobs, chunksize=4) if r is not None]
    X = np.stack([r[0] for r in res])
    y = np.array([r[1] for r in res])
    t = np.array([r[2] for r in res])
    return X, y, t


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    t0 = time.time()
    tr_jobs, va_jobs = [], []
    for k, obj in enumerate(perception.CLASSES):
        for i in range(n):
            s = 320000 + 1000 * k + i
            table = "wood" if i % 2 == 0 else "dr%d" % (i % 8)
            tr_jobs.append((obj, s, table, True))
    names = catalog.names()
    for task, kind in (("A", "rigid"), ("B", "soft")):
        for k, obj in enumerate(catalog.names(kind=kind)):
            for table in ("wood", "cloth"):
                for i in range(6):
                    seed = 310000 + 100 * k + i + (0 if task == "A" else 5000) + (0 if table == "wood" else 50)
                    va_jobs.append((obj, seed, table, False))
    eval_only = os.environ.get("EVAL_ONLY") == "1"
    Xtr, ytr, _ = build(tr_jobs[:24] if eval_only else tr_jobs)
    Xva, yva, va_table = build(va_jobs)
    t_data = time.time() - t0
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    dev = "cuda"
    net = perception.make_cropnet(len(perception.CLASSES)).to(dev)
    if eval_only:
        ck = torch.load(os.path.join(out, "cropnet.pt"), map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    yt = torch.tensor(ytr, dtype=torch.long)
    t1 = time.time()
    epochs, bs = (0 if eval_only else 25), 128
    g = torch.Generator().manual_seed(0)
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(yt), generator=g)
        tot = 0.0
        for b in range(0, len(yt), bs):
            idx = perm[b:b + bs]
            xb = Xt[idx].clone()
            k = int(torch.randint(0, 4, (1,), generator=g))
            xb = torch.rot90(xb, k, dims=(2, 3))
            if bool(torch.randint(0, 2, (1,), generator=g)):
                xb = torch.flip(xb, dims=(3,))
            xb = (xb * (0.8 + 0.4 * torch.rand(len(idx), 1, 1, 1, generator=g)) +
                  0.08 * (torch.rand(len(idx), 3, 1, 1, generator=g) - 0.5)).clamp(0, 1)
            loss = torch.nn.functional.cross_entropy(net(xb.to(dev)), yt[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        hist.append(round(tot / len(yt), 4))
    t_train = time.time() - t1
    net.eval()
    with torch.no_grad():
        logits = net((torch.tensor(Xva, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0).to(dev)).float().cpu().numpy()
    acc = {}
    per = {}
    for task, kind in (("A", "rigid"), ("B", "soft")):
        voc = [perception.CLASSES.index(n) for n in catalog.names(kind=kind)]
        for table in ("wood", "cloth"):
            m = np.array([(perception.CLASSES[c] in catalog.names(kind=kind)) and t == table for c, t in zip(yva, va_table)])
            pred = np.array(voc)[np.argmax(logits[m][:, voc], axis=1)]
            acc["%s_%s" % (kind, table)] = "%d/%d" % (int((pred == yva[m]).sum()), int(m.sum()))
            for c, p_ in zip(yva[m], pred):
                key = perception.CLASSES[c]
                per.setdefault(key, [0, 0])
                per[key][0] += int(c == p_)
                per[key][1] += 1
    path = os.path.join(out, "cropnet.pt")
    if not eval_only:
        torch.save({"state_dict": net.state_dict(), "classes": perception.CLASSES}, path)
    summ = {"n_train": int(len(ytr)), "n_val": int(len(yva)), "epochs": epochs, "loss": hist, "accuracy": acc,
            "per_object": {k: "%d/%d" % tuple(v) for k, v in per.items()},
            "seconds_data": round(t_data, 1), "seconds_train_gpu": round(t_train, 1),
            "device": torch.cuda.get_device_name(0), "hip": torch.version.hip}
    json.dump(summ, open(os.path.join(out, "classifier_eval%s.json" % ("_v2mask" if eval_only else "")), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
