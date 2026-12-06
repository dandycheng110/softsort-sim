# -*- coding: utf-8 -*-
"""Choose the gate thresholds from the calibration episodes and the sector map, then lock them.

  python3 scripts/calibrate_gate.py RESULTS_DIR configs/gate.json

Rules (fixed before looking at any test episode):
  det_min, margin_min : keep 90 % of the correctly-classified calibration detections
  food_min / nonfood_min : fixed by risk (food box contamination is the costly error)
  load_min_rigid / _soft : half-way between "held" and "not held" grip torque at the lift check
                           (calibration attempts, labelled by whether the object really rose)
  fan                 : the polar box of sector-map cells where the oracle succeeded in >= 4 of 6 objects
Writes gate.json with the thresholds, how each was obtained, and a SHA-256 of the thresholds.
"""
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from softsort import gate


def load(d):
    out = []
    for p in sorted(glob.glob(os.path.join(glob.escape(d), "*.json"))):
        out.append(json.load(open(p)))
    return out


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main():
    res, outp = sys.argv[1], sys.argv[2]
    cal = load(os.path.join(res, "calib", "act_gate-off")) + load(os.path.join(res, "calib", "rule_gate-off"))
    sec = load(os.path.join(res, "sector", "oracle_gate-off"))
    cfg = dict(gate.DEFAULT_CFG)
    prov = {}
    good_det, good_margin = [], []
    for r in cal:
        for p in r["perception"][:1]:
            if p.get("found") and p.get("class") == r["obj"]:
                good_det.append(p["det_score"])
                good_margin.append(p["margin"])
    if good_det:
        cfg["det_min"] = round(pct(good_det, 0.10), 4)
        cfg["margin_min"] = round(pct(good_margin, 0.10), 4)
    prov["det_min"] = "10th percentile of det_score over %d correctly classified calibration detections" % len(good_det)
    prov["margin_min"] = "10th percentile of class margin over the same detections"
    prov["food_min"] = "fixed 0.75 by risk (a non-food item in the food box is the costly error)"
    prov["nonfood_min"] = "fixed 0.60 by risk"
    from softsort.runner import CHK_LIFT
    for kind in ("rigid", "soft"):
        held, empty = [], []
        for r in cal:
            if r["kind"] != kind or not r["attempts"] or r["attempts"][0].get("lifted_gt") is None:
                continue
            for c in r["gate_calls"]:
                if c["stage"] == "in_transit" and c.get("step") == CHK_LIFT:
                    (held if r["attempts"][0]["lifted_gt"] else empty).append(abs(c["inputs"]["load"]))
                    break
        lo_held = pct(held, 0.05)
        hi_empty = pct(empty, 0.95) if empty else 0.0
        key = "load_min_%s" % kind
        if lo_held is not None:
            thr = (lo_held + (hi_empty or 0.0)) / 2.0 if hi_empty is not None and hi_empty < lo_held else lo_held * 0.5
            cfg[key] = round(thr, 4)
        prov[key] = "midpoint of 5th pct |load| when held (%s) and 95th pct when not held (%s); n=%d/%d" % (
            None if lo_held is None else round(lo_held, 4), None if hi_empty is None else round(hi_empty, 4), len(held), len(empty))
    if sec:
        cells = {}
        for r in sec:
            k = (round(r["r"], 3), round(r["deg"], 1))
            cells.setdefault(k, []).append(1 if r["success"] else 0)
        good = [k for k, v in cells.items() if sum(v) >= 4]
        if good:
            rs = sorted(set(k[0] for k in good))
            ds = sorted(set(k[1] for k in good))
            cfg["fan_r"] = [round(rs[0] - 0.0125, 4), round(rs[-1] + 0.0125, 4)]
            cfg["fan_deg"] = [round(ds[0] - 6.0, 1), round(ds[-1] + 6.0, 1)]
        prov["fan"] = "bounding box (+ half a grid step) of sector cells where the oracle succeeded on >= 4 of 6 objects (%d/%d cells)" % (
            len(good), len(cells))
    blob = json.dumps(cfg, sort_keys=True).encode()
    doc = {"gate_version": gate.GATE_VERSION, "thresholds": cfg, "provenance": prov,
           "thresholds_sha256": hashlib.sha256(blob).hexdigest(),
           "calibration_episodes": len(cal), "sector_episodes": len(sec)}
    json.dump(doc, open(outp, "w"), indent=1, sort_keys=True)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
