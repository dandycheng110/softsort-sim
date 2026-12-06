# -*- coding: utf-8 -*-
"""Run the locked protocol on the GPU host and write one JSON record per episode.

  python3 scripts/evaluate.py RESULTS_DIR --sets nominal,cloth --workers 6
      [--act-a DIR] [--act-b DIR] [--bank PATH] [--gate configs/gate.json]

Every finished episode is a file; re-running skips files that already exist, so the run can be
interrupted and resumed.  Each worker computes one episode at a time (batch size 1) so results
do not depend on how episodes are spread over workers.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

_W = {}


def _init(args):
    import torch
    from softsort import gate, perception
    from softsort.policy_act import ActRunner
    from softsort.runner import Runner
    torch.manual_seed(0)
    owl, clf = None, None
    if args.get("perc_mode", "cnn") == "cnn":
        clf = perception.CropClassifier(args["clf"], "cuda")
    else:
        owl = perception.Owl("cuda")
        owl.bank = perception.ExemplarBank.load(args["bank"])
    acts = {}
    if args.get("act_a"):
        acts["A"] = ActRunner(args["act_a"], "cuda")
    if args.get("act_b"):
        acts["B"] = ActRunner(args["act_b"], "cuda")
    cfg = json.load(open(args["gate"]))["thresholds"] if args.get("gate") else gate.DEFAULT_CFG
    _W["runner"] = Runner(owl=owl, acts=acts, gate_cfg=cfg, perc_mode=args.get("perc_mode", "cnn"), clf=clf)
    _W["dev"] = {"torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0)}


def _job(j):
    ep, policy, g, path = j
    if os.path.exists(path):
        return path, "skip", 0.0
    t0 = time.time()
    try:
        rec = _W["runner"].run(ep, policy, g == "on")
        rec["device"] = _W["dev"]
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, sort_keys=True)
        os.replace(tmp, path)
        return path, "ok", time.time() - t0
    except Exception as e:
        import traceback
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return path, "error: %s" % e, time.time() - t0


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sets", default="nominal,cloth,shift,unseen,sector")
    ap.add_argument("--policies", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol.json"))
    ap.add_argument("--gate", default=os.path.join(ROOT, "configs", "gate.json"))
    ap.add_argument("--bank", default="")
    ap.add_argument("--clf", default="")
    ap.add_argument("--act-a", default="")
    ap.add_argument("--act-b", default="")
    ap.add_argument("--perc-mode", default="cnn")
    a = ap.parse_args()
    proto = json.load(open(a.protocol))
    want_sets = set(a.sets.split(","))
    want_pol = set(a.policies.split(",")) if a.policies else None
    jobs = []
    for run in proto["runs"]:
        if run["set"] not in want_sets or (want_pol and run["policy"] not in want_pol):
            continue
        d = os.path.join(a.out, run["set"], "%s_gate-%s" % (run["policy"], run["gate"]))
        os.makedirs(d, exist_ok=True)
        for ep in proto["sets"][run["set"]]:
            jobs.append((ep, run["policy"], run["gate"], os.path.join(d, ep["id"] + ".json")))
    todo = [j for j in jobs if not os.path.exists(j[3])]
    meta = {"protocol_sha256": sha256(a.protocol), "gate_sha256": sha256(a.gate) if os.path.exists(a.gate) else None,
            "bank_sha256": sha256(a.bank) if a.bank else None, "clf_sha256": sha256(a.clf) if a.clf else None, "jobs": len(jobs), "todo": len(todo), "workers": a.workers,
            "act_a": a.act_a, "act_b": a.act_b, "perc_mode": a.perc_mode}
    os.makedirs(a.out, exist_ok=True)
    json.dump(meta, open(os.path.join(a.out, "run_%d.json" % int(time.time())), "w"), indent=1)
    print(json.dumps(meta), flush=True)
    args = {"bank": a.bank, "clf": a.clf, "act_a": a.act_a, "act_b": a.act_b,
            "gate": a.gate if os.path.exists(a.gate) else None, "perc_mode": a.perc_mode}
    t0 = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(args,)) as pool:
        for path, status, dt in pool.imap_unordered(_job, todo, chunksize=1):
            done += 1
            if status != "ok" or done % 25 == 0:
                print("%d/%d %.0fs %s %s" % (done, len(todo), time.time() - t0, status, os.path.basename(path)), flush=True)
    print("DONE %d jobs in %.0f s" % (len(todo), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
