# -*- coding: utf-8 -*-
"""One evaluation episode: perception -> pre-grasp gate -> policy -> in-hand checks -> outcome.

policy  = "oracle" (scripted planner with ground-truth pose: upper reference),
          "rule"   (scripted planner with the perceived pose: non-learned baseline),
          "act"    (ACT policy trained on ROCm, conditioned on the perceived pose).
gate_on = True enforces the quality gate; False runs the same pipeline ungated (the gate
          is still evaluated "observe-only" so its signals are logged).
Ground truth is used only to score the outcome (and for the oracle).
"""
import math
import time

import numpy as np

from . import catalog, expert, gate, perception
from .env import Env
from .policy_act import env_state
from .robot import HOME


def _phase_end(name):
    i = 0
    for n, k in expert.PHASES_V2:
        i += k
        if n == name:
            return i - 1
    raise KeyError(name)


TOTAL = sum(k for _, k in expert.PHASES_V2)
CHK_POST = _phase_end("hold")
CHK_LIFT = _phase_end("lift")
CHK_REL = _phase_end("lower")


def target_of(task, obj):
    if task == "A":
        return "cup"
    return "food" if catalog.spec(obj)["food"] else "nonfood"


class Runner:
    def __init__(self, owl=None, acts=None, gate_cfg=None, perc_mode="cnn", clf=None):
        self.owl = owl
        self.clf = clf
        self.acts = acts or {}
        self.cfg = gate_cfg or gate.DEFAULT_CFG
        self.cfg11 = dict(self.cfg, size_ref="outline")
        self.cfg_run = self.cfg
        self.cfg_sha = gate.cfg_sha256(self.cfg)
        self.perc_mode = perc_mode
        self.refs = {}

    def ref(self, task, table):
        key = (task, table)
        if key not in self.refs:
            e = Env(task, None, 0, 0, 0, table=table)
            self.refs[key] = e.render("top", perception.IMG, perception.IMG)
            e.close()
        return self.refs[key]

    # ---------------- perception ----------------
    def perceive(self, env, task, table):
        img = env.render("top", perception.IMG, perception.IMG)
        if self.perc_mode == "cnn":
            det = perception.detect_cnn(self.clf, img, self.ref(task, table), task)
        elif self.perc_mode == "region":
            det = perception.detect_region(self.owl, img, self.ref(task, table), task)
        else:
            det = perception.detect(self.owl, img, task, mode=self.perc_mode)
        if not det["found"]:
            return det, None, None
        out = perception.outline(img, self.ref(task, table), det["box_px"])
        if out is None:
            return det, None, None
        return det, out, perception.request_from(det, out)

    @staticmethod
    def pre_signals(det, out):
        if not det.get("found") or out is None:
            return {"found": False}
        r, deg = catalog.to_polar(out["x"], out["y"])
        sp = catalog.spec(det["class"])
        return {"found": True, "det_score": det["det_score"], "margin": det["margin"], "cls": det["class"],
                "cls_food": bool(sp["food"]), "food_prob": det["food_prob"], "r": round(r, 6), "deg": round(deg, 4),
                "width_meas": out["len_minor"], "width_class": sp["grasp"]["width"],
                "outline_class": catalog.OUTLINE_W.get(det["class"])}

    # ---------------- one attempt ----------------
    def attempt(self, env, task, policy, req, dest_xy, gate_on, calls):
        pl = expert.plan(env.robot, req, dest_xy)
        if not pl["ok"]:
            return {"status": "plan_fail", "reason": pl["reason"]}
        expert.apply_grip_force(env, pl["info"]["grip_force"])
        jaw = pl["info"]["jaw_yaw"]
        act, es = None, None
        if policy == "act":
            act = self.acts[task]
            act.reset()
            es = env_state(pl["info"])
        z0 = float(env.obj_center()[2])
        lifted = None
        kind = "soft" if req.get("soft") else "rigid"
        for i in range(TOTAL):
            a = act.step(env.q(), es, i) if act is not None else pl["steps"][i][1]
            env.step(a)
            if i == CHK_LIFT:
                lifted = bool(env.obj_center()[2] - z0 > 0.03)          # scoring only
            if i in (CHK_POST, CHK_LIFT, CHK_REL):
                q = env.q()
                sig = {"gap": round(float(env.robot.gap(q[5])), 6), "load": round(float(env.grip_load()), 6), "kind": kind}
                stage = "post_grasp" if i == CHK_POST else "in_transit"
                res = gate.STAGES[stage](sig, self.cfg_run)
                calls.append({"stage": stage, "step": i, "inputs": sig, "decision": res["decision"],
                              "reasons": res["reasons"], "observe_only": not gate_on})
                if gate_on and res["decision"] == "BLOCK":
                    return {"status": "block", "lifted_gt": lifted, "at_step": i, "reasons": res["reasons"],
                            "jaw": round(jaw, 6), "grip_force": pl["info"]["grip_force"]}
        return {"status": "done", "lifted_gt": lifted, "jaw": round(jaw, 6), "grip_force": pl["info"]["grip_force"]}

    # ---------------- episode ----------------
    def run(self, ep, policy, gate_on):
        """policy "act11"/"rule11": like act/rule, but with gate v1.1 and every ABSTAIN move (to the
        to-confirm tray) executed by the scripted planner -- a safety action should not depend on
        the component the gate does not trust."""
        if policy in ("act11", "rule11"):
            self.cfg_run = self.cfg11
            base = policy[:-2]
        else:
            self.cfg_run = self.cfg
            base = policy
        return self._run(ep, policy, base, gate_on)

    def _run(self, ep, policy, base, gate_on):
        t0 = time.time()
        task, obj, table = ep["task"], ep["obj"], ep["table"]
        x, y = catalog.polar(ep["r"], ep["deg"])
        env = Env(task, obj, x, y, ep["yaw"], table=table)
        calls, attempts, percs = [], [], []
        decision, reasons, route = None, [], None
        n_block = 0
        while True:
            if base == "oracle":
                req = expert.gt_request(env)
                pre = {"decision": "PASS", "reasons": ["ORACLE"], "route": target_of(task, obj)}
            else:
                det, out, req = self.perceive(env, task, table)
                sig = self.pre_signals(det, out)
                c = env.obj_center()
                p = {"found": bool(det.get("found")), "class": det.get("class"), "det_score": det.get("det_score"),
                     "margin": det.get("margin"), "food_prob": det.get("food_prob"), "probs": det.get("probs")}
                if out is not None:
                    p.update({"x": out["x"], "y": out["y"], "width": out["len_minor"],
                              "pos_err_mm": round(1000 * math.hypot(out["x"] - c[0], out["y"] - c[1]), 3)})
                percs.append(p)
                gres = gate.pre_grasp(sig, task, self.cfg_run)
                calls.append({"stage": "pre_grasp", "task": task, "inputs": sig, "decision": gres["decision"],
                              "reasons": gres["reasons"], "route": gres["route"], "observe_only": not gate_on})
                if gate_on:
                    pre = gres
                elif not sig.get("found"):
                    pre = {"decision": "ABSTAIN", "reasons": ["NO_DETECTION"], "route": "stay"}
                else:
                    pre = {"decision": "PASS", "reasons": ["UNGATED"],
                           "route": "cup" if task == "A" else ("food" if sig["cls_food"] else "nonfood")}
            route = pre["route"]
            if route == "stay":
                decision, reasons = "ABSTAIN", pre["reasons"]
                break
            cont = env.containers[route]
            # a safety move (ABSTAIN -> to-confirm tray) must not depend on the component the gate
            # does not trust: it is always executed by the scripted planner.
            exec_pol = "rule" if pre["decision"] == "ABSTAIN" else base
            res = self.attempt(env, task, exec_pol, req, (cont["x"], cont["y"]), gate_on, calls)
            attempts.append(res)
            if res["status"] == "plan_fail":
                decision, reasons = ("ABSTAIN" if gate_on else "FAILED"), ["PLAN_" + res["reason"]]
                break
            if res["status"] == "block":
                n_block += 1
                ab = gate.after_block(n_block, self.cfg_run)
                calls.append({"stage": "after_block", "inputs": {"n_blocks": n_block}, "decision": ab["decision"],
                              "reasons": ab["reasons"], "observe_only": False})
                for _, a in expert.go_home_steps(env.q(), phi_open=0.6):
                    env.step(a)
                for _ in range(10):                      # same start state as every demonstration
                    env.step(HOME)
                if ab["decision"] == "ABSTAIN":
                    decision, reasons = "ABSTAIN", ab["reasons"]
                    break
                continue
            decision, reasons = pre["decision"], pre["reasons"]
            break
        where = env.where()
        target = target_of(task, obj)
        sp = env.spec
        rec = {
            "episode_id": ep["id"], "set": ep["set"], "seed": ep["seed"], "task": task, "obj": obj,
            "split": sp["split"], "kind": sp["kind"], "food": bool(sp["food"]), "table": table,
            "r": ep["r"], "deg": ep["deg"], "yaw": ep["yaw"],
            "policy": policy, "gate": "on" if gate_on else "off",
            "decision": decision, "reasons": reasons, "route": route,
            "where": where, "target": target, "success": where == target,
            "wrong_box": bool(task == "B" and where in ("food", "nonfood") and where != target),
            "contamination": bool(task == "B" and where == "food" and not sp["food"]),
            "n_attempts": len(attempts), "n_blocks": n_block,
            "first_lift_gt": attempts[0].get("lifted_gt") if attempts else None,
            "attempts": attempts, "gate_calls": calls, "perception": percs,
            "gate_cfg_sha256": gate.cfg_sha256(self.cfg_run), "perception_mode": self.perc_mode,
            "wall_s": round(time.time() - t0, 3),
        }
        env.close()
        return rec
