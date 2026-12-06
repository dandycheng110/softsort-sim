# -*- coding: utf-8 -*-
"""Close-up images for the slides: scene overviews, object gallery, fingertip pads, grasp sequences.

  python3 scripts/render_gallery.py OUT_DIR
Uses the scripted planner with ground-truth poses (pictures only; no numbers come from here).
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from softsort import catalog, expert, scene
from softsort.env import Env


def cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def shot(env, c, w=960, h=640, opt=None):
    r = mujoco.Renderer(env.m, h, w)
    if opt is None:
        r.update_scene(env.d, camera=c)
    else:
        r.update_scene(env.d, camera=c, scene_option=opt)
    img = r.render().copy()
    r.close()
    return img


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(255, 255, 255))
    d.text((4, 3), text, fill=(20, 20, 20))
    return np.asarray(im)


def save(img, path):
    Image.fromarray(img).save(path)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    # 1. scene overviews
    for name, task, obj, table, rr, dg in (("scene_A", "A", "screw_m6x10", "wood", 0.18, 10.0),
                                           ("scene_B", "B", "sponge", "wood", 0.18, -10.0),
                                           ("scene_B_cloth", "B", "tea_bag", "cloth", 0.18, 15.0)):
        x, y = catalog.polar(rr, dg)
        e = Env(task, obj, x, y, 0.5, table=table)
        save(shot(e, cam([0.11, 0.0, 0.03], 0.62, 200, -32)), os.path.join(out, name + ".png"))
        save(shot(e, cam([0.12, 0.0, 0.0], 0.55, 180, -88)), os.path.join(out, name + "_top.png"))
        e.close()
    # 2. object gallery
    tiles = []
    for obj in catalog.names("rigid") + catalog.names("soft"):
        sp = catalog.spec(obj)
        task = "A" if sp["kind"] == "rigid" else "B"
        x, y = catalog.polar(0.20, 0.0)
        e = Env(task, obj, x, y, 0.6)
        c = e.obj_center()
        dist = 0.10 if sp["kind"] == "rigid" else 0.16
        img = shot(e, cam([c[0], c[1], c[2]], dist, 150, -35), 400, 300)
        tag = "%s%s" % (obj.replace("_", " "), " (unseen)" if sp["split"] == "unseen" else "")
        tiles.append(label(img, tag))
        e.close()
    rows = [np.concatenate(tiles[i:i + 6], 1) for i in (0, 6)]
    save(np.concatenate(rows, 0), os.path.join(out, "objects_gallery.png"))
    # 3. fingertip pads close-up (collision geometry shown)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 1
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
    panels = []
    for pads in (False, True):
        scene.SOFT_CFG["pads"] = pads
        x, y = catalog.polar(0.18, 0.0)
        e = Env("A", "hex_nut_m10", x, y, 0.0)
        g = expert.gt_request(e)
        pl = expert.plan(e.robot, g, (0.05, 0.16))
        q = np.concatenate([pl["info"]["q_grasp"], [pl["info"]["phi_close"] + 0.05]])
        e.robot.set_q(e.d, q)
        mujoco.mj_forward(e.m, e.d)
        pin = e.d.site_xpos[e.robot.site]
        for az in (90, 0):
            panels.append(label(shot(e, cam(pin + np.array([0.0, 0.0, -0.002]), 0.09, az, -5), 480, 360, opt),
                                ("with fingertip pads" if pads else "original jaws") + " az %d" % az))
        e.close()
    scene.SOFT_CFG["pads"] = True
    save(np.concatenate([np.concatenate(panels[0:2], 1), np.concatenate(panels[2:4], 1)], 0),
         os.path.join(out, "pads_closeup.png"))
    # 4. grasp sequences that follow the gripper
    for name, task, obj, rr, dg, yaw in (("seq_sponge", "B", "sponge", 0.19, 5.0, 0.4),
                                         ("seq_screw", "A", "screw_m6x10", 0.18, -10.0, 1.0),
                                         ("seq_teabag", "B", "tea_bag", 0.17, 12.0, -0.5),
                                         ("seq_pompom", "B", "pom_pom", 0.20, -15.0, 0.0)):
        x, y = catalog.polar(rr, dg)
        e = Env(task, obj, x, y, yaw)
        g = expert.gt_request(e)
        lay = scene.container_list(task)
        d = lay["cup"] if task == "A" else lay["food" if e.spec["food"] else "nonfood"]
        pl = expert.plan(e.robot, g, (d["x"], d["y"]))
        expert.apply_grip_force(e, pl["info"]["grip_force"])
        want = {"descend": "1 approach", "close": "2 squeeze", "lift": "3 lift", "carry": "4 carry",
                "release": "5 release", "settle": "6 in the box"}
        frames = []
        steps = pl["steps"]
        for i, (ph, a) in enumerate(steps):
            e.step(a)
            nxt = steps[i + 1][0] if i + 1 < len(steps) else None
            if ph in want and nxt != ph:
                pin = e.d.site_xpos[e.robot.site].copy()
                look = pin + np.array([0.0, 0.0, -0.012])
                frames.append(label(shot(e, cam(look, 0.16 if task == "B" else 0.11, 200, -25), 400, 300), want[ph]))
        save(np.concatenate(frames, 1), os.path.join(out, name + ".png"))
        e.close()
    print("done", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
