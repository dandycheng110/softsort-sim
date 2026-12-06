# -*- coding: utf-8 -*-
"""Demo videos: re-run chosen episodes with the same models and gate, rendering every control step.

  python3 scripts/record_videos.py OUT_DIR --clf PATH --act-a DIR --act-b DIR --gate configs/gate.json \
      EPISODE_ID:POLICY:GATE [...]
Writes OUT_DIR/<episode>_<policy>_gate-<g>.mp4 (front view with the top camera inset) and a JSON with the record.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from softsort import gate, perception
from softsort import env as env_mod
from softsort.policy_act import ActRunner
from softsort.runner import Runner


class Recorder:
    """Wrap Env.step so that every control step is rendered."""

    def __init__(self):
        self.frames = []

    def patch(self):
        orig = env_mod.Env.step
        rec = self

        def step(self_env, a):
            orig(self_env, a)
            front = self_env.render("front", 640, 480)
            top = self_env.render("top", 480, 480)[60:420, 60:420]
            inset = top[::2, ::2]
            f = front.copy()
            f[8:8 + inset.shape[0], 640 - 8 - inset.shape[1]:640 - 8] = inset
            rec.frames.append(f)
        env_mod.Env.step = step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("items", nargs="+")
    ap.add_argument("--clf", required=True)
    ap.add_argument("--act-a", default="")
    ap.add_argument("--act-b", default="")
    ap.add_argument("--gate", default=os.path.join(ROOT, "configs", "gate.json"))
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol.json"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    proto = json.load(open(a.protocol))
    eps = {e["id"]: e for st in proto["sets"].values() for e in st}
    clf = perception.CropClassifier(a.clf, "cuda")
    acts = {}
    if a.act_a:
        acts["A"] = ActRunner(a.act_a, "cuda")
    if a.act_b:
        acts["B"] = ActRunner(a.act_b, "cuda")
    cfg = json.load(open(a.gate))["thresholds"] if os.path.exists(a.gate) else gate.DEFAULT_CFG
    runner = Runner(acts=acts, gate_cfg=cfg, perc_mode="cnn", clf=clf)
    rec = Recorder()
    rec.patch()
    import imageio.v3 as iio
    for item in a.items:
        eid, pol, g = item.split(":")
        rec.frames = []
        r = runner.run(eps[eid], pol, g == "on")
        name = "%s_%s_gate-%s" % (eid, pol, g)
        path = os.path.join(a.out, name + ".mp4")
        try:
            iio.imwrite(path, np.stack(rec.frames), fps=20, codec="libx264", plugin="pyav")
        except Exception as e:  # fall back to GIF at a lower rate
            print("mp4 failed (%s), writing gif" % e)
            iio.imwrite(os.path.join(a.out, name + ".gif"), np.stack(rec.frames[::3]), duration=150, loop=0)
        json.dump(r, open(os.path.join(a.out, name + ".json"), "w"), indent=1, sort_keys=True)
        print(name, r["decision"], r["where"], r["success"], len(rec.frames))


if __name__ == "__main__":
    main()
