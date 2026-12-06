# -*- coding: utf-8 -*-
"""Scripted demonstrator: top-down pick, carry, place.  Produces 20 Hz joint targets.

The same planner is used (a) with ground-truth object pose to record demonstrations,
and (b) with the *perceived* pose as the non-learned "rule baseline" in the evaluation.
"""
import math

import numpy as np

from .robot import HOME, reach_seeds
from .scene import FINGERTIP_BELOW_PINCH

CARRY_Z = 0.074       # pinch-site height while carrying (fingertip ~6.4 cm above the table)
DROP_Z = 0.066
PRE_DZ = 0.055        # approach height above the grasp point
SIDE_CLEAR = 0.003    # gap left between the fixed jaw pad and the object before closing
OPEN_EXTRA = 0.016    # extra opening beyond the object width
TIP_CLEAR = 0.0008     # fingertip height above the table at the grasp
GRIP_FORCE_FULL = 2.94  # N m, official STS3215 limit in the Menagerie MJCF
GRIP_FORCE_FLAT = 1.2

# Planner options (the first version is kept for the ablation table in the report):
#   v1: drop with the pinch site over the container, release to the approach opening, fast carry
#   v2: drop with the OBJECT centre over the container, wide release for soft objects, slower carry
PLAN_CFG = {"version": "v2"}

# phase name -> duration in control steps (20 Hz)
PHASES_V1 = [("approach", 32), ("descend", 20), ("close", 16), ("hold", 6), ("lift", 20),
             ("carry", 32), ("lower", 10), ("release", 10), ("settle", 6), ("retreat", 10), ("home", 32)]
PHASES_V2 = [("approach", 32), ("descend", 20), ("close", 16), ("hold", 6), ("lift", 24),
             ("carry", 44), ("lower", 10), ("release", 10), ("settle", 6), ("retreat", 10), ("home", 32)]
PHASES = PHASES_V2


def phases():
    return PHASES_V1 if PLAN_CFG.get("version") == "v1" else PHASES_V2


def grasp_from_estimate(est, spec_grasp=None):
    """est: dict(x, y, yaw_obj, width, height, period_deg, soft, squeeze).  Returns the grasp request."""
    return dict(est)


def _smooth(u):
    return u * u * (3 - 2 * u)


def plan(robot, g, dest_xy, seed=HOME):
    """g: grasp request with keys x, y, yaw (jaw-closing azimuth), width, height, period, soft, squeeze.

    Returns dict(ok, steps=[(phase, ctrl6)], info) -- joint targets for every control step."""
    w, h = float(g["width"]), float(g["height"])
    yaw = float(g["yaw"])
    pinch_z = max(h / 2.0, FINGERTIP_BELOW_PINCH + TIP_CLEAR)
    period = math.radians(g.get("period_deg", 180.0))

    def pinch_xy(yy):
        off = w / 2.0 + SIDE_CLEAR
        return g["x"] - off * math.cos(yy), g["y"] - off * math.sin(yy)

    # choose the jaw azimuth (object symmetry gives several equivalent ones) at grasp height
    best = None
    k = 1 if period <= 0 else max(1, int(round(2 * math.pi / period)))
    cands = [yaw + i * 2 * math.pi / k for i in range(k)] if period > 0 else [yaw + i * math.pi / 4 for i in range(8)]
    for yy in cands:
        px, py = pinch_xy(yy)
        ok = False
        for sd in reach_seeds(px, py):
            q, ok, pe, re_ = robot.ik((px, py, pinch_z), yy, sd)
            if ok:
                break
        if ok:
            cost = abs(((q[4] - 0.0) + math.pi) % (2 * math.pi) - math.pi)
            if best is None or cost < best[0]:
                best = (cost, yy, q)
    if best is None:
        return {"ok": False, "reason": "IK_GRASP"}
    _, yy, q_grasp = best
    px, py = pinch_xy(yy)
    q_pre, ok1, _, _ = robot.ik((px, py, pinch_z + PRE_DZ), yy, q_grasp)
    q_lift, ok2, _, _ = robot.ik((px, py, CARRY_Z), yy, q_grasp)
    if not (ok1 and ok2):
        return {"ok": False, "reason": "IK_PATH"}
    v2 = PLAN_CFG.get("version") != "v1"
    off = (w / 2.0 + SIDE_CLEAR) if v2 else 0.0
    dbest = None
    for k8 in range(8):                     # jaw azimuth at the container: any; keep the wrist calm
        yd = yy + k8 * math.pi / 4
        dx, dy = dest_xy[0] - off * math.cos(yd), dest_xy[1] - off * math.sin(yd)
        qd, okd, _, _ = robot.ik((dx, dy, CARRY_Z), yd, q_lift)
        if not okd:
            continue
        cost = abs(((qd[4] - q_lift[4]) + math.pi) % (2 * math.pi) - math.pi) + 0.3 * float(np.linalg.norm(qd[:4] - q_lift[:4]))
        if dbest is None or cost < dbest[0]:
            dbest = (cost, yd, qd, dx, dy)
    if dbest is None:
        return {"ok": False, "reason": "IK_DEST"}
    _, yd, q_dest, dx, dy = dbest
    dres = {"yaw": yd}
    q_drop, ok3, _, _ = robot.ik((dx, dy, DROP_Z), yd, q_dest)
    if not ok3:
        q_drop = q_dest

    phi_open = min(robot.phi_for_gap(w + SIDE_CLEAR + OPEN_EXTRA), robot.hi[5] - 0.05)
    phi_release = phi_open
    if v2 and g.get("soft"):
        phi_release = min(robot.phi_for_gap(w + 0.045), robot.hi[5] - 0.05)
    if g.get("soft"):
        phi_close = robot.phi_for_gap(max(w * (1.0 - float(g.get("squeeze", 0.3))), 0.002))
    else:
        phi_close = robot.phi_for_gap(max(w - 0.002, 0.0)) - 0.08
    phi_close = max(phi_close, robot.lo[5])
    # gripper torque limit by shape: flat & wide parts get squeezed out (and light ones jump)
    # under the full 2.94 N m servo torque; long or tiny parts need it.
    grip_force = GRIP_FORCE_FLAT if (not g.get("soft") and h <= 0.013 and w >= 0.015) else GRIP_FORCE_FULL
    phi_home = HOME[5]

    def wp(q5, phi):
        return np.concatenate([np.asarray(q5, float), [phi]])

    keys = {
        "approach": (wp(seed[:5], seed[5] if len(seed) > 5 else phi_home), wp(q_pre, phi_open)),
        "descend": (wp(q_pre, phi_open), wp(q_grasp, phi_open)),
        "close": (wp(q_grasp, phi_open), wp(q_grasp, phi_close)),
        "hold": (wp(q_grasp, phi_close), wp(q_grasp, phi_close)),
        "lift": (wp(q_grasp, phi_close), wp(q_lift, phi_close)),
        "carry": (wp(q_lift, phi_close), wp(q_dest, phi_close)),
        "lower": (wp(q_dest, phi_close), wp(q_drop, phi_close)),
        "release": (wp(q_drop, phi_close), wp(q_drop, phi_release)),
        "settle": (wp(q_drop, phi_release), wp(q_drop, phi_release)),
        "retreat": (wp(q_drop, phi_release), wp(q_dest, phi_release)),
        "home": (wp(q_dest, phi_release), HOME.copy()),
    }
    steps = []
    for name, n in phases():
        a, b = keys[name]
        for i in range(n):
            u = _smooth((i + 1) / n)
            steps.append((name, a + (b - a) * u))
    info = {"jaw_yaw": yy, "pinch": [px, py, pinch_z], "phi_open": phi_open, "phi_close": phi_close,
            "phi_release": phi_release, "q_dest": q_dest.tolist(), "grip_force": grip_force,
            "q_grasp": q_grasp.tolist(), "dest_yaw": dres["yaw"]}
    return {"ok": True, "steps": steps, "info": info}


def go_home_steps(q_now, n=32, phi_open=None):
    """Safety routine used after a BLOCK: open the jaw, rise, return to the rest pose."""
    q0 = np.asarray(q_now, float).copy()
    q1 = q0.copy()
    if phi_open is not None:
        q1[5] = phi_open
    out = []
    for i in range(8):
        u = _smooth((i + 1) / 8)
        out.append(("unblock_open", q0 + (q1 - q0) * u))
    for i in range(n):
        u = _smooth((i + 1) / n)
        out.append(("unblock_home", q1 + (HOME - q1) * u))
    return out


def gt_request(env):
    """Grasp request built from ground truth (used for demonstrations and the oracle)."""
    sp = env.spec
    g = sp["grasp"]
    c = env.obj_center()
    yaw_obj = env.obj_yaw()
    jaw = yaw_obj + (math.pi / 2 if g["axis"] == "y" else 0.0)
    return {"x": float(c[0]), "y": float(c[1]), "yaw": float(jaw), "width": g["width"], "height": g["height"],
            "period_deg": g["period_deg"], "soft": sp["kind"] == "soft",
            "squeeze": g.get("squeeze", 0.3)}


def apply_grip_force(env, f):
    a = env.robot.aid[5]
    env.m.actuator_forcerange[a] = [-float(f), float(f)]
    env.m.actuator_forcelimited[a] = 1
