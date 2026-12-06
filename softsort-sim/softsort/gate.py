# -*- coding: utf-8 -*-
"""Deterministic quality gate.  Standard library only, so the validator can replay it anywhere.

Every attempt is judged three times:
  pre_grasp   : is the perception good enough to act, and where should the object go?
  post_grasp  : after closing -- is something really between the jaws?
  in_transit  : after lifting and before releasing -- is it still held?

Decisions: PASS (act), ABSTAIN (do not sort; move to the to-confirm tray if it is safe
to touch, otherwise leave it), BLOCK (open, go home, try again; at most max_regrasp times).
Each decision carries reason codes.  Thresholds live in configs/gate.json and are
locked (SHA-256) before the test seeds are run.
"""
import hashlib
import json

GATE_VERSION = "softsort-gate/1.1"   # 1.1: size check against the outline width (1.0 used the grasp width)


def cfg_sha256(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

DEFAULT_CFG = {
    "det_min": 0.10,           # OWLv2 best-box score below this -> LOW_CONFIDENCE
    "margin_min": 0.08,        # top-1 minus top-2 class probability -> AMBIGUOUS_CLASS
    "food_min": 0.75,          # to enter the FOOD box, P(food) must reach this (contamination risk)
    "nonfood_min": 0.60,       # to enter the NON-FOOD box, P(non-food) must reach this
    "size_rel_tol": 0.60,      # |measured width - class width| / class width -> SIZE_MISMATCH
    "fan_r": [0.105, 0.255],   # verified sector (from the sector map), metres from the pan axis
    "fan_deg": [-50.0, 50.0],
    "gap_min": 0.0040,         # jaw gap that must remain after closing on an object (m)
    "load_min_rigid": 0.30,    # |gripper torque| while holding a rigid part (N m)
    "load_min_soft": 0.03,     # ... a soft object (squeezed gently, so the torque is small)
    "max_regrasp": 2,
    "size_ref": "outline",     # compare the measured width with the object's top-view outline width
}


def pre_grasp(sig, task, cfg=None):
    """sig keys: found, det_score, margin, cls, cls_food(bool), food_prob, r, deg, width_meas, width_class."""
    cfg = cfg or DEFAULT_CFG
    reasons = []
    if not sig.get("found") or sig.get("r") is None:
        return {"decision": "ABSTAIN", "reasons": ["NO_DETECTION"], "route": "stay"}
    if sig["det_score"] < cfg["det_min"]:
        reasons.append("LOW_CONFIDENCE")
    if sig["margin"] < cfg["margin_min"]:
        reasons.append("AMBIGUOUS_CLASS")
    outside = not (cfg["fan_r"][0] <= sig["r"] <= cfg["fan_r"][1] and cfg["fan_deg"][0] <= sig["deg"] <= cfg["fan_deg"][1])
    if outside:
        reasons.append("OUTSIDE_VERIFIED_FAN")
    # configs without "size_ref" are gate 1.0 (first test run): compare with the grasp width
    wc = sig.get("outline_class") if cfg.get("size_ref", "grasp") == "outline" else sig.get("width_class")
    if wc and sig.get("width_meas") is not None and abs(sig["width_meas"] - wc) / wc > cfg["size_rel_tol"]:
        reasons.append("SIZE_MISMATCH")
    if task == "B":
        if sig["cls_food"]:
            if sig["food_prob"] < cfg["food_min"]:
                reasons.append("FOOD_UNSURE")
        elif 1.0 - sig["food_prob"] < cfg["nonfood_min"]:
            reasons.append("NONFOOD_UNSURE")
    if task == "A":
        target = "cup"
    else:
        target = "food" if sig["cls_food"] else "nonfood"
    if not reasons:
        return {"decision": "PASS", "reasons": ["OK"], "route": target}
    route = "confirm" if (task == "B" and not outside) else "stay"
    return {"decision": "ABSTAIN", "reasons": reasons, "route": route}


def post_grasp(sig, cfg=None):
    """sig keys: gap (m), load (N m), kind.  Called right after the jaw has closed."""
    cfg = cfg or DEFAULT_CFG
    reasons = []
    lmin = cfg["load_min_soft"] if sig.get("kind") == "soft" else cfg["load_min_rigid"]
    if sig["gap"] < cfg["gap_min"]:
        reasons.append("JAW_CLOSED_ON_NOTHING")
    if abs(sig["load"]) < lmin:
        reasons.append("NO_GRIP_FORCE")
    return {"decision": "PASS" if not reasons else "BLOCK", "reasons": reasons or ["OK"]}


def in_transit(sig, cfg=None):
    """sig keys: gap, load, kind.  Called after lifting and again before releasing."""
    cfg = cfg or DEFAULT_CFG
    reasons = []
    lmin = cfg["load_min_soft"] if sig.get("kind") == "soft" else cfg["load_min_rigid"]
    if sig["gap"] < cfg["gap_min"] or abs(sig["load"]) < lmin:
        reasons.append("SLIPPED")
    return {"decision": "PASS" if not reasons else "BLOCK", "reasons": reasons or ["OK"]}


def after_block(n_blocks, cfg=None):
    cfg = cfg or DEFAULT_CFG
    if n_blocks > cfg["max_regrasp"]:
        return {"decision": "ABSTAIN", "reasons": ["REGRASP_LIMIT"], "route": "stay"}
    return {"decision": "RETRY", "reasons": ["REGRASP_%d" % n_blocks]}


STAGES = {"pre_grasp": pre_grasp, "post_grasp": post_grasp, "in_transit": in_transit}


def replay(call, cfg=None):
    """Recompute one logged gate call from its logged inputs."""
    if call["stage"] == "after_block":
        return after_block(call["inputs"]["n_blocks"], cfg)
    fn = STAGES[call["stage"]]
    if call["stage"] == "pre_grasp":
        return fn(call["inputs"], call["task"], cfg)
    return fn(call["inputs"], cfg)
