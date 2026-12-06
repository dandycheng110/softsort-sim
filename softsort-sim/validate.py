#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-verify published SoftSort-Sim results on any computer.

No GPU, no simulator, no third-party packages: Python 3.8+ standard library only.

    python3 validate.py results

Checks
  1. every file listed in results/MANIFEST.json still has its recorded SHA-256,
     and MANIFEST.json itself matches results/MANIFEST.sha256
  2. every episode required by the locked protocol is present exactly once
  3. every logged gate decision is reproduced by softsort/gate.py with the thresholds that run used
     (the locked configs in results/gate.json, or the defaults for the observe-only calibration runs)
  4. every number in results/metrics.json is reproduced from the episode records by softsort/metrics.py
Exit code 0 only if all four pass.
"""
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from softsort import gate, metrics  # noqa: E402  (both are standard-library only)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
    ok_all = True
    # 1. hashes
    man_p = os.path.join(res, "MANIFEST.json")
    want_man = open(os.path.join(res, "MANIFEST.sha256")).read().split()[0]
    got_man = sha256_file(man_p)
    man = json.load(open(man_p))
    bad = [rel for rel, h in man["files"].items() if sha256_file(os.path.join(res, rel)) != h]
    c1 = (got_man == want_man) and not bad
    print("[1] SHA-256 of %d files + manifest: %s%s" % (len(man["files"]), "PASS" if c1 else "FAIL",
                                                        "" if c1 else " (changed: %s)" % (bad[:5] or ["MANIFEST.json"])))
    ok_all &= c1
    # 2. completeness
    proto = json.load(open(os.path.join(res, "protocol.json")))
    recs, missing, dup = [], 0, 0
    for run in proto["runs"]:
        d = os.path.join(res, "episodes", run["set"], "%s_gate-%s" % (run["policy"], run["gate"]))
        seen = set()
        for ep in proto["sets"][run["set"]]:
            p = os.path.join(d, ep["id"] + ".json")
            if not os.path.exists(p):
                missing += 1
                continue
            r = json.load(open(p))
            if r["episode_id"] in seen:
                dup += 1
            seen.add(r["episode_id"])
            recs.append(r)
    c2 = missing == 0 and dup == 0
    print("[2] protocol completeness: %d episodes, %d missing, %d duplicated: %s" % (len(recs), missing, dup, "PASS" if c2 else "FAIL"))
    ok_all &= c2
    # 3. gate replay
    locked = json.load(open(os.path.join(res, "gate.json")))["thresholds"]
    v11 = dict(locked, size_ref="outline")
    legacy_default = {k: v for k, v in gate.DEFAULT_CFG.items() if k != "size_ref"}   # first test run (gate 1.0)
    cfgs = {gate.cfg_sha256(c): c for c in (locked, v11, gate.DEFAULT_CFG, legacy_default)}
    n_calls, n_bad, unknown = 0, 0, 0
    for r in recs:
        cfg = cfgs.get(r.get("gate_cfg_sha256"))
        if cfg is None:
            unknown += 1
            continue
        for c in r["gate_calls"]:
            n_calls += 1
            out = gate.replay(c, cfg)
            same = out["decision"] == c["decision"] and out["reasons"] == c["reasons"]
            if c["stage"] == "pre_grasp":
                same = same and out["route"] == c["route"]
            n_bad += 0 if same else 1
    c3 = n_bad == 0 and unknown == 0 and n_calls > 0
    print("[3] gate replay: %d decisions recomputed, %d differ, %d records with unknown thresholds: %s" % (
        n_calls, n_bad, unknown, "PASS" if c3 else "FAIL"))
    ok_all &= c3
    # 4. metrics
    pub = json.load(open(os.path.join(res, "metrics.json")))
    test = [r for r in recs if r["set"] in ("nominal", "cloth", "shift", "unseen", "sector", "calib")]
    again = {"summary": metrics.summarize(test), "sector_map": metrics.sector_map(test)}
    c4 = json.dumps(again, sort_keys=True) == json.dumps({k: pub[k] for k in ("summary", "sector_map")}, sort_keys=True)
    print("[4] metrics recomputed from %d records match metrics.json: %s" % (len(test), "PASS" if c4 else "FAIL"))
    ok_all &= c4
    print("ALL CHECKS PASS" if ok_all else "SOME CHECKS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
