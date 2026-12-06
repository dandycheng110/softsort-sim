# -*- coding: utf-8 -*-
"""Object catalog, container layout and sampling regions for SoftSort-Sim.

Units: metres, radians (unless a name ends with _deg).
World frame: arm base at the origin, x forward, y to the arm's left, z up.
The shoulder_pan axis sits at PAN_AXIS (from the SO-101 URDF / Menagerie MJCF).

split = "train"  : used for demonstrations and the nominal tests
split = "unseen" : never shown to the policy; used only for the
                   "another object model" generalisation test.
"""
import math

PAN_AXIS = (0.0388353, 0.0)

# --------------------------------------------------------------------------
# Rigid objects (Task A: rigid part -> cup).
# geoms are given in the object body frame; "grasp" describes the pinch:
#   axis      : object-frame direction along which the jaws close ("x" or "y")
#   width     : object extent along that axis at the pinch point (m)
#   height    : object height when resting (m)
#   period_deg: rotational symmetry about z (0 = round, any yaw is the same)
# --------------------------------------------------------------------------
RIGID = {
    "screw_m6x10": {
        "split": "train", "food": False,
        "label": "M6x10 socket head screw",
        "prompts": ["a metal screw", "a small steel screw"],
        "mass": 0.006, "rgba": (0.72, 0.73, 0.76, 1), "metal": True,
        # lying on its side, length along body x: head x in [-0.006, 0], shaft x in [0, 0.010]
        "geoms": [
            {"type": "cylinder", "size": (0.005, 0.003), "pos": (-0.003, 0, 0), "euler": (0, math.pi / 2, 0)},
            {"type": "cylinder", "size": (0.003, 0.005), "pos": (0.005, 0, 0), "euler": (0, math.pi / 2, 0)},
        ],
        "z0": 0.0051, "center_x": -0.003,       # grasp the 10 mm head (the 6 mm shank is below the min jaw gap)
        "grasp": {"axis": "y", "width": 0.010, "height": 0.010, "period_deg": 180},
    },
    "hex_nut_m10": {
        "split": "train", "food": False,
        "label": "M10 hex nut",
        "prompts": ["a hex nut", "a metal nut"],
        "mass": 0.011, "rgba": (0.66, 0.67, 0.70, 1), "metal": True,
        "geoms": [{"type": "hexprism", "size": (0.0095, 0.004), "pos": (0, 0, 0), "euler": (0, 0, 0)}],
        "z0": 0.0041, "center_x": 0.0,
        "grasp": {"axis": "x", "width": 0.0165, "height": 0.008, "period_deg": 60},
    },
    "wood_cube": {
        "split": "train", "food": False,
        "label": "25 mm wooden cube",
        "prompts": ["a wooden cube", "a wooden block"],
        "mass": 0.010, "rgba": (0.80, 0.62, 0.38, 1), "metal": False,
        "geoms": [{"type": "box", "size": (0.0125, 0.0125, 0.0125), "pos": (0, 0, 0), "euler": (0, 0, 0)}],
        "z0": 0.0126, "center_x": 0.0,
        "grasp": {"axis": "x", "width": 0.025, "height": 0.025, "period_deg": 90},
    },
    "aa_battery": {
        "split": "train", "food": False,
        "label": "AA battery",
        "prompts": ["an AA battery", "a battery"],
        "mass": 0.023, "rgba": (0.15, 0.55, 0.25, 1), "metal": False,
        "geoms": [{"type": "cylinder", "size": (0.00725, 0.025), "pos": (0, 0, 0), "euler": (0, math.pi / 2, 0)}],
        "z0": 0.0073, "center_x": 0.0,
        "grasp": {"axis": "y", "width": 0.0145, "height": 0.0145, "period_deg": 180},
    },
    "bottle_cap": {
        "split": "train", "food": False,
        "label": "plastic bottle cap",
        "prompts": ["a bottle cap", "a plastic cap"],
        "mass": 0.002, "rgba": (0.15, 0.35, 0.85, 1), "metal": False,
        "geoms": [{"type": "cylinder", "size": (0.015, 0.006), "pos": (0, 0, 0), "euler": (0, 0, 0)}],
        "z0": 0.0061, "center_x": 0.0,
        "grasp": {"axis": "x", "width": 0.030, "height": 0.012, "period_deg": 0},
    },
    # ---- unseen object model (never in demonstrations) ----
    "bolt_m8x30": {
        "split": "unseen", "food": False,
        "label": "M8x30 hex bolt",
        "prompts": ["a metal bolt", "a hex bolt"],
        "mass": 0.016, "rgba": (0.60, 0.61, 0.64, 1), "metal": True,
        # lying: hex head (across corners 15 mm, 5.5 mm thick) at x in [-0.0055, 0], shaft x in [0, 0.030]
        "geoms": [
            {"type": "hexprism", "size": (0.0075, 0.00275), "pos": (-0.00275, 0, 0), "euler": (0, math.pi / 2, 0)},
            {"type": "cylinder", "size": (0.004, 0.015), "pos": (0.015, 0, 0), "euler": (0, math.pi / 2, 0)},
        ],
        "z0": 0.0076, "center_x": 0.012,
        "grasp": {"axis": "y", "width": 0.008, "height": 0.013, "period_deg": 180},
    },
}

# --------------------------------------------------------------------------
# Soft objects (Task B: sort into food / non-food boxes).
# MuJoCo flexcomp with dof="trilinear" (8 control nodes, linear elasticity).
# --------------------------------------------------------------------------
SOFT = {
    "sponge": {
        "split": "train", "food": False,
        "label": "kitchen sponge",
        "prompts": ["a green kitchen sponge", "a sponge"],
        "type": "grid", "count": (3, 3, 3), "spacing": (0.035, 0.02, 0.0125),
        "mass": 0.008, "young": 2.0e4, "poisson": 0.3, "damping": 0.002,
        "rgba": (0.55, 0.82, 0.22, 1),
        "grasp": {"axis": "y", "width": 0.040, "height": 0.025, "period_deg": 180, "squeeze": 0.20},
    },
    "tea_bag": {
        "split": "train", "food": True,
        "label": "tea bag",
        "prompts": ["a tea bag", "a paper tea bag"],
        # pyramid-style bag, 4.5 x 4 x 1.8 cm.  A flat 1.2 cm bag was tried first: 5/24 with the scripted
        # planner (slips out of the rotating jaw); the 1.8 cm bag reached 19/24 on the same poses.
        "type": "grid", "count": (3, 3, 2), "spacing": (0.0225, 0.020, 0.018),
        "mass": 0.003, "young": 3.0e4, "poisson": 0.3, "damping": 0.002,
        "rgba": (0.93, 0.89, 0.78, 1),
        "grasp": {"axis": "y", "width": 0.040, "height": 0.018, "period_deg": 180, "squeeze": 0.20},
    },
    "pom_pom": {
        "split": "train", "food": False,
        "label": "pom-pom",
        "prompts": ["a pink pom-pom", "a fluffy ball"],
        "type": "ellipsoid", "count": (5, 5, 5), "spacing": (0.010, 0.010, 0.010),
        "mass": 0.002, "young": 4.0e3, "poisson": 0.3, "damping": 0.002,
        "rgba": (0.95, 0.32, 0.62, 1),
        "grasp": {"axis": "x", "width": 0.040, "height": 0.040, "period_deg": 0, "squeeze": 0.20},
    },
    "paper_ball": {
        "split": "train", "food": False,
        "label": "crumpled paper ball",
        "prompts": ["a crumpled paper ball", "a ball of paper"],
        "type": "ellipsoid", "count": (5, 5, 5), "spacing": (0.0105, 0.0105, 0.0100),
        "mass": 0.004, "young": 3.0e4, "poisson": 0.3, "damping": 0.002,
        "rgba": (0.97, 0.97, 0.95, 1),
        "grasp": {"axis": "x", "width": 0.042, "height": 0.040, "period_deg": 0, "squeeze": 0.20},
    },
    # ---- unseen object models ----
    "marshmallow": {
        "split": "unseen", "food": True,
        "label": "marshmallow",
        "prompts": ["a marshmallow", "a white marshmallow"],
        "type": "grid", "count": (3, 3, 3), "spacing": (0.0135, 0.0135, 0.0125),
        "mass": 0.007, "young": 1.0e4, "poisson": 0.3, "damping": 0.002,
        "rgba": (0.99, 0.95, 0.93, 1),
        "grasp": {"axis": "x", "width": 0.027, "height": 0.025, "period_deg": 90, "squeeze": 0.20},
    },
    "dish_cloth": {
        "split": "unseen", "food": False,
        "label": "folded dish cloth",
        "prompts": ["a folded blue cloth", "a dish cloth"],
        "type": "grid", "count": (3, 3, 2), "spacing": (0.025, 0.022, 0.014),
        "mass": 0.006, "young": 1.0e4, "poisson": 0.3, "damping": 0.002,
        "rgba": (0.22, 0.45, 0.85, 1),
        "grasp": {"axis": "y", "width": 0.044, "height": 0.014, "period_deg": 180, "squeeze": 0.20},
    },
}

# Soft-object compliance for the gripper default (overridden per object by "squeeze").
SOFT_SQUEEZE_DEFAULT = 0.20


def spec(name):
    if name in RIGID:
        d = dict(RIGID[name]); d["kind"] = "rigid"; d["name"] = name
        return d
    if name in SOFT:
        d = dict(SOFT[name]); d["kind"] = "soft"; d["name"] = name
        return d
    raise KeyError(name)


def names(kind=None, split=None):
    out = []
    for n, d in list(RIGID.items()) + list(SOFT.items()):
        k = "rigid" if n in RIGID else "soft"
        if kind and k != kind:
            continue
        if split and d["split"] != split:
            continue
        out.append(n)
    return out


def polar(r, deg):
    """Point at distance r from the pan axis, at azimuth deg (0 = straight ahead)."""
    a = math.radians(deg)
    return (PAN_AXIS[0] + r * math.cos(a), PAN_AXIS[1] + r * math.sin(a))


def to_polar(x, y):
    dx, dy = x - PAN_AXIS[0], y - PAN_AXIS[1]
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))


# --------------------------------------------------------------------------
# Containers.  Drop points must be reachable with a top-down gripper at the
# carry height (fingertip about 6-7 cm above the table).
# --------------------------------------------------------------------------
def _c(kind, r, deg, **kw):
    x, y = polar(r, deg)
    d = {"kind": kind, "x": x, "y": y, "r": r, "deg": deg}
    d.update(kw)
    return d

LAYOUTS_V1 = {   # first layout (kept for the ablation table): boxes too small for a 7 cm sponge
    "A": {"cup": _c("cup", 0.165, 88.0, radius=0.034, height=0.040, rgba=(0.96, 0.96, 0.96, 1))},
    "B": {
        "food": _c("box", 0.165, 88.0, half=0.038, height=0.030, rgba=(0.12, 0.55, 0.60, 1)),
        "nonfood": _c("box", 0.165, -88.0, half=0.038, height=0.030, rgba=(0.35, 0.38, 0.45, 1)),
        "confirm": _c("box", 0.222, -63.0, half=0.032, height=0.022, rgba=(0.95, 0.55, 0.10, 1)),
    },
}

LAYOUTS = {
    # Task A: rigid parts into a small cup on the left.
    "A": {
        "cup": _c("cup", 0.165, 90.0, radius=0.034, height=0.040, rgba=(0.96, 0.96, 0.96, 1)),
    },
    # Task B: food box (left), to-confirm tray (front-left), non-food box (right).
    "B": {
        "food": _c("box", 0.170, 92.0, half=0.048, height=0.025, rgba=(0.12, 0.55, 0.60, 1)),
        "confirm": _c("box", 0.180, 60.0, half=0.034, height=0.018, rgba=(0.95, 0.55, 0.10, 1)),
        "nonfood": _c("box", 0.170, -92.0, half=0.048, height=0.025, rgba=(0.35, 0.38, 0.45, 1)),
    },
}

# --------------------------------------------------------------------------
# Sampling regions ("fan" = the sector in front of the arm seen by the camera).
# --------------------------------------------------------------------------
FAN = {"r": (0.13, 0.23), "deg": (-38.0, 38.0)}          # training / nominal
FAN_SWEEP_R = (0.13, 0.155, 0.18, 0.205, 0.23)            # grid for the sector map
FAN_SWEEP_DEG = (-38.0, -25.3, -12.7, 0.0, 12.7, 25.3, 38.0)
# "displacement" test: just outside the training fan (beyond the far edge or the side edges)
SHIFT_BANDS = [   # outside the training fan but still reachable and clear of the containers
    {"r": (0.235, 0.250), "deg": (-28.0, 28.0)},
    {"r": (0.105, 0.120), "deg": (-30.0, 30.0)},
    {"r": (0.14, 0.20), "deg": (-50.0, -43.0)},
]

TABLES = ("wood", "cloth")   # nominal table and the "changed table cloth" condition


# Top-view minor extent of each object model (what the camera outline measures).  The gate's size
# check v1.1 compares against this; v1.0 compared against the grasp width, which is wrong for parts
# whose head is wider than the shank (all 20 unseen bolts were refused as SIZE_MISMATCH).
OUTLINE_W = {"screw_m6x10": 0.01, "hex_nut_m10": 0.0175, "wood_cube": 0.025, "aa_battery": 0.0145, "bottle_cap": 0.03, "bolt_m8x30": 0.015, "sponge": 0.04, "tea_bag": 0.04, "pom_pom": 0.04, "paper_ball": 0.042, "marshmallow": 0.027, "dish_cloth": 0.044}
