# -*- coding: utf-8 -*-
"""Render close-up frames of one expert episode (used to diagnose grasp/release failures)."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from PIL import Image
from softsort import catalog, expert, scene
from softsort.env import Env

def run(task, obj, rr, dg, yaw, out, phases, cfg=None, tag=""):
    scene.SOFT_CFG.update((cfg or {}).get("scene", {}))
    x, y = catalog.polar(rr, dg)
    env = Env(task, obj, x, y, yaw)
    g = expert.gt_request(env)
    if cfg and "squeeze" in cfg: g["squeeze"] = cfg["squeeze"]
    sp = env.spec
    dest = catalog.LAYOUTS["A"]["cup"] if task == "A" else catalog.LAYOUTS["B"]["food" if sp["food"] else "nonfood"]
    pl = expert.plan(env.robot, g, (dest["x"], dest["y"]))
    frames, log = [], []
    # a close camera that follows the pinch site
    for i, (ph, a) in enumerate(pl["steps"]):
        env.step(a)
        if ph in phases and i % 2 == 0:
            pin = env.d.site_xpos[env.robot.site].copy()
            env.m.cam_pos[env.m.camera("side").id] = pin + np.array([0.0, -0.16, 0.06])
            img = env.render("side", 320, 240)
            frames.append(img)
            log.append([i, ph, env.where(), np.round(env.obj_center(), 3).tolist(), round(float(env.q()[5]), 3), round(env.grip_load(), 2)])
    rows = [np.concatenate(frames[j:j + 6] + [np.zeros_like(frames[0])] * (6 - len(frames[j:j + 6])), 1) for j in range(0, min(len(frames), 24), 6)]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, "dbg_%s%s.png" % (obj, tag)))
    json.dump(log, open(os.path.join(out, "dbg_%s%s.json" % (obj, tag)), "w"))
    return env.where(), log

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    c1 = {"scene": {"radius": 0.001, "density": 1, "solref": "0.005 1", "pads": True}}
    print(run("B", "sponge", 0.2178, -5.0, 0.6, out, ("lower", "release", "settle", "retreat"), c1)[0])
    print(run("A", "hex_nut_m10", 0.15, 10.0, 0.2, out, ("lift", "carry", "lower", "release", "settle"))[0])
