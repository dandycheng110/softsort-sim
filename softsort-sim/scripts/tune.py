# -*- coding: utf-8 -*-
"""Engineering probes used while building the simulator.

  python3 scripts/tune.py home  OUT     # search a folded rest pose that keeps the fan visible
  python3 scripts/tune.py nut   OUT     # trace one hex-nut grasp
  python3 scripts/tune.py soft  OUT     # soft-object grasp configurations (difficulty -> fix table)
"""
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from softsort import catalog, expert, scene
from softsort.env import Env
from softsort import robot as robot_mod


def cmd_home(out):
    e = Env("B", None, 0, 0, 0)
    m, d, r = e.m, e.d, e.robot
    arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in
                 [m.body(n).id for n in ("upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")]]
    best = []
    for lift, elbow, wf in itertools.product(np.linspace(-1.74, 0.6, 14), np.linspace(-1.68, 1.68, 15),
                                             np.linspace(-1.65, 1.65, 15)):
        q = np.array([0.0, lift, elbow, wf, 0.0, 0.3])
        d.qpos[r.qadr] = q
        mujoco.mj_kinematics(m, d)
        xs = d.geom_xpos[arm_geoms]
        rad = m.geom_rbound[arm_geoms]
        xmax = float(np.max(xs[:, 0] + rad))
        zmin = float(np.min(xs[:, 2] - rad))
        if zmin < 0.02 or elbow < 0.3:      # keep the same elbow family as the grasp postures
            continue
        best.append((xmax, zmin, q.tolist()))
    best.sort(key=lambda b: b[0])
    # check the swing from each candidate to a far grasp posture does not scrape the table
    far = r.ik_best((0.25, 0.10, 0.012), 0.0, robot_mod.REACH, period=math.pi)
    good = []
    for xmax, zmin, qq in best[:60]:
        q0 = np.array(qq); q1 = np.concatenate([far["q"], [0.3]]); lowest = 9.0
        for u in np.linspace(0, 1, 25):
            d.qpos[r.qadr] = q0 + (q1 - q0) * (u * u * (3 - 2 * u))
            mujoco.mj_kinematics(m, d)
            lowest = min(lowest, float(np.min(d.geom_xpos[arm_geoms][:, 2] - m.geom_rbound[arm_geoms])))
        good.append((xmax, zmin, lowest, qq))
    good = [g_ for g_ in good if g_[2] > -0.005]
    res = {"top5": good[:5], "n_ok": len(best)}
    q = np.array(good[0][3])
    r.set_q(d, q)
    mujoco.mj_forward(m, d)
    from PIL import Image
    Image.fromarray(e.render("top", 640, 640)).save(out + "/home_top.png")
    Image.fromarray(e.render("front", 640, 480)).save(out + "/home_front.png")
    json.dump(res, open(out + "/home.json", "w"), indent=1)
    print(json.dumps(res)[:800])


def run_one(args):
    try:
        return _run_one(args)
    except Exception as e:  # keep the sweep going; the error is part of the record
        task, obj, rr, dg, yaw, cfg = args
        return {"obj": obj, "r": rr, "deg": dg, "yaw": yaw, "cfg": cfg.get("name"), "error": "%s: %s" % (type(e).__name__, str(e)[:200])}


def _run_one(args):
    task, obj, rr, dg, yaw, cfg = args
    scene.SOFT_CFG.update(cfg.get("scene", {}))
    expert.PLAN_CFG.update(cfg.get("plan", {}))
    x, y = catalog.polar(rr, dg)
    env = Env(task, obj, x, y, yaw)
    g = expert.gt_request(env)
    if "squeeze" in cfg:
        g["squeeze"] = cfg["squeeze"]
    sp = env.spec
    lay = scene.container_list(task)
    dest = lay["cup"] if task == "A" else lay["food" if sp["food"] else "nonfood"]
    pl = expert.plan(env.robot, g, (dest["x"], dest["y"]))
    rec = {"obj": obj, "r": rr, "deg": dg, "yaw": yaw, "cfg": cfg.get("name"), "plan_ok": pl["ok"]}
    if not pl["ok"]:
        rec["reason"] = pl["reason"]
        return rec
    z0 = float(env.obj_center()[2])
    if not os.environ.get("GRIP_FORCE"):
        expert.apply_grip_force(env, pl["info"]["grip_force"])
    t0 = time.time()
    unstable = 0
    for i, (ph, a) in enumerate(pl["steps"]):
        env.step(a)
        nxt = pl["steps"][i + 1][0] if i + 1 < len(pl["steps"]) else None
        if ph == "hold" and nxt != "hold":
            rec["phi_hold"] = round(float(env.q()[5]), 4)
            rec["load_hold"] = round(env.grip_load(), 3)
        if ph == "lift" and nxt != "lift":
            rec["lift_dz"] = round(float(env.obj_center()[2]) - z0, 4)
        if ph == "lower" and nxt != "lower":
            rec["held_at_dest"] = env.where() == "held"
        if ph == "settle" and nxt != "settle":
            rec["after_release"] = env.where()
    unstable = int(env.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
    rec.update({"where": env.where(), "sim_s": round(time.time() - t0, 3), "unstable": unstable,
                "lifted": rec.get("lift_dz", 0) > 0.03})
    if sp["kind"] == "soft":
        ext = env.obj_extent()
        rec["extent"] = np.round(ext, 4).tolist()
    rec["success"] = rec["where"] == ("cup" if task == "A" else ("food" if sp["food"] else "nonfood"))
    env.close()
    return rec


def cmd_nut(out):
    res = []
    for dg, yaw in ((10.0, 0.2), (0.0, 0.0), (-20.0, 0.5)):
        res.append(run_one(("A", "hex_nut_m10", 0.15, dg, yaw, {"name": "nut"})))
    # trace one
    x, y = catalog.polar(0.15, 10.0)
    env = Env("A", "hex_nut_m10", x, y, 0.2)
    g = expert.gt_request(env)
    pl = expert.plan(env.robot, g, (0.05, 0.16))
    tr = []
    for i, (ph, a) in enumerate(pl["steps"][:80]):
        env.step(a)
        if i % 4 == 3:
            pin = env.d.site_xpos[env.robot.site]
            tr.append([ph, np.round(env.obj_center(), 4).tolist(), np.round(pin, 4).tolist(), round(float(env.q()[5]), 3)])
    json.dump({"runs": res, "trace": tr, "grasp": g, "info": pl["info"]}, open(out + "/nut.json", "w"), indent=1)
    for r_ in res:
        print(json.dumps(r_))
    print(json.dumps(tr[8:20]))


V1 = {"radius": 0.001, "density": 1, "solref": "0.005 1", "pads": False, "layout": "v1"}
SOFT_CFGS = [   # cumulative fixes, identical poses (ablation table for the report)
    {"name": "S1_first_version", "scene": dict(V1), "plan": {"version": "v1"}, "squeeze": 0.30},
    {"name": "S2_+grip_pads", "scene": dict(V1, pads=True), "plan": {"version": "v1"}, "squeeze": 0.30},
    {"name": "S3_+gentle_squeeze20", "scene": dict(V1, pads=True), "plan": {"version": "v1"}, "squeeze": 0.20},
    {"name": "S4_+bigger_boxes", "scene": dict(V1, pads=True, layout="v2"), "plan": {"version": "v1"}, "squeeze": 0.20},
    {"name": "S5_+object_centred_drop_slow_carry_wide_release", "scene": dict(V1, pads=True, layout="v2"), "plan": {"version": "v2"}, "squeeze": 0.20},
]


def cmd_rigid(out):
    """All rigid objects (train + unseen) at random fan poses with the final configuration."""
    delta = float(os.environ.get("PAD_DELTA", "0.17"))
    gf = os.environ.get("GRIP_FORCE")
    cfg = {"name": "final", "scene": {"pads": True, "layout": "v2", "pad_delta": delta,
                                      "grip_force": float(gf) if gf else None}, "plan": {"version": "v2"}}
    rng = np.random.default_rng(321)
    objs = catalog.names(kind="rigid")
    jobs = [("A", o, float(rng.uniform(*catalog.FAN["r"])), float(rng.uniform(*catalog.FAN["deg"])),
             float(rng.uniform(-math.pi, math.pi)), cfg) for o in objs for _ in range(8)]
    with mp.get_context("fork").Pool(12) as pool:
        recs = pool.map(run_one, jobs, chunksize=1)
    json.dump(recs, open(out + "/rigid.json", "w"), indent=1)
    for o in objs:
        rr_ = [r_ for r_ in recs if r_["obj"] == o]
        print(o, "%d/%d" % (sum(r_.get("success", False) for r_ in rr_), len(rr_)),
              [r_.get("where", r_.get("error", r_.get("reason"))) for r_ in rr_])


def cmd_soft(out, cfgs=None, objs=None, n_pos=8):
    cfgs = cfgs or SOFT_CFGS
    objs = objs or catalog.names(kind="soft")
    rng = np.random.default_rng(123)
    poses = [(float(rng.uniform(*catalog.FAN["r"])), float(rng.uniform(*catalog.FAN["deg"])),
              float(rng.uniform(-math.pi, math.pi))) for _ in range(n_pos)]
    jobs = [("B", o, rr, dg, yaw, c) for c in cfgs for o in objs for (rr, dg, yaw) in poses]
    with mp.get_context("fork").Pool(12) as pool:
        recs = pool.map(run_one, jobs, chunksize=1)
    json.dump(recs, open(out + "/soft.json", "w"), indent=1)
    table = {}
    for c in cfgs:
        rows = [r_ for r_ in recs if r_["cfg"] == c["name"]]
        per = {}
        for o in objs:
            rr_ = [r_ for r_ in rows if r_["obj"] == o]
            per[o] = "%d/%d lift %d/%d" % (sum(r_.get("success", False) for r_ in rr_), len(rr_),
                                           sum(r_.get("lifted", False) for r_ in rr_), len(rr_))
        table[c["name"]] = {"success": sum(r_.get("success", False) for r_ in rows), "n": len(rows),
                            "stuck": sum(r_.get("after_release") == "held" for r_ in rows),
                            "unstable": sum(r_.get("unstable", 0) > 0 for r_ in rows), "per_obj": per}
    json.dump(table, open(out + "/soft_table.json", "w"), indent=1)
    for k, v in table.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    {"home": cmd_home, "nut": cmd_nut, "soft": cmd_soft, "rigid": cmd_rigid}[cmd](out)
