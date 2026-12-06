# -*- coding: utf-8 -*-
"""Write configs/protocol.json: every evaluation episode, fixed by seed (run once, then locked).

Seed ranges (disjoint):  demos 100000/200000 (record_demos.py), exemplar photos 300000/310000,
calibration 400000, test 500000+, sector map 600000+.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from softsort import catalog


def ep(set_name, seed, task, obj, table, r, deg, yaw):
    return {"id": "%s-%d" % (set_name, seed), "set": set_name, "seed": seed, "task": task, "obj": obj, "table": table,
            "r": round(float(r), 6), "deg": round(float(deg), 4), "yaw": round(float(yaw), 6)}


def fan_pose(rng, region=None):
    region = region or catalog.FAN
    return float(rng.uniform(*region["r"])), float(rng.uniform(*region["deg"])), float(rng.uniform(-math.pi, math.pi))


def main():
    sets = {}
    rigid, soft = catalog.names("rigid", "train"), catalog.names("soft", "train")
    # calibration (thresholds are chosen on these, never on test)
    cal = []
    for k, o in enumerate(rigid):
        for i in range(4):
            s = 400000 + 100 * k + i
            cal.append(ep("calib", s, "A", o, "wood", *fan_pose(np.random.default_rng(s))))
    for k, o in enumerate(soft):
        for i in range(5):
            s = 410000 + 100 * k + i
            cal.append(ep("calib", s, "B", o, "wood", *fan_pose(np.random.default_rng(s))))
    sets["calib"] = cal
    # nominal test + the same poses on the changed table cloth (paired)
    nom, cloth = [], []
    for task, objs, base, n in (("A", rigid, 500000, 8), ("B", soft, 520000, 10)):
        for k, o in enumerate(objs):
            for i in range(n):
                s = base + 100 * k + i
                pose = fan_pose(np.random.default_rng(s))
                nom.append(ep("nominal", s, task, o, "wood", *pose))
                cloth.append(ep("cloth", s, task, o, "cloth", *pose))
    sets["nominal"], sets["cloth"] = nom, cloth
    # displacement: just outside the training fan
    sh = []
    for task, objs, base, n in (("A", rigid, 540000, 8), ("B", soft, 545000, 10)):
        for k, o in enumerate(objs):
            for i in range(n):
                s = base + 100 * k + i
                rng = np.random.default_rng(s)
                band = catalog.SHIFT_BANDS[i % len(catalog.SHIFT_BANDS)]
                sh.append(ep("shift", s, task, o, "wood", *fan_pose(rng, band)))
    sets["shift"] = sh
    # another object model: never in the demonstrations
    un = []
    for task, objs, base, n in (("A", catalog.names("rigid", "unseen"), 560000, 20), ("B", catalog.names("soft", "unseen"), 570000, 10)):
        for k, o in enumerate(objs):
            for i in range(n):
                s = base + 100 * k + i
                un.append(ep("unseen", s, task, o, "wood", *fan_pose(np.random.default_rng(s))))
    sets["unseen"] = un
    # sector map: every rigid object on the 5 x 7 polar grid of the fan
    sm = []
    for k, o in enumerate(catalog.names("rigid")):
        for a, rr in enumerate(catalog.FAN_SWEEP_R):
            for b, dg in enumerate(catalog.FAN_SWEEP_DEG):
                s = 600000 + 1000 * k + 10 * a + b
                yaw = float(np.random.default_rng(s).uniform(-math.pi, math.pi))
                sm.append(ep("sector", s, "A", o, "wood", rr, dg, yaw))
    sets["sector"] = sm
    runs = []
    for st in ("nominal", "cloth", "shift", "unseen"):
        for pol, g in (("act", "on"), ("act", "off"), ("rule", "on"), ("rule", "off"), ("oracle", "off")):
            runs.append({"set": st, "policy": pol, "gate": g})
    runs += [{"set": "sector", "policy": "oracle", "gate": "off"}, {"set": "sector", "policy": "act", "gate": "off"}]
    runs += [{"set": "calib", "policy": "act", "gate": "off"}, {"set": "calib", "policy": "rule", "gate": "off"}]
    proto = {"name": "softsort-sim protocol", "version": 1, "sets": sets, "runs": runs,
             "counts": {k: len(v) for k, v in sets.items()}}
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "protocol.json")
    json.dump(proto, open(out, "w"), indent=1, sort_keys=True)
    print(json.dumps(proto["counts"]))


if __name__ == "__main__":
    main()
