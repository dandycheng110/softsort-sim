# -*- coding: utf-8 -*-
"""SoftSort-Sim environment: one task object, SO-101 arm, containers, cameras."""
import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from . import catalog, scene
from .robot import HOME, Robot

CONTROL_DT = 0.05     # 20 Hz policy / recording rate


class Env:
    def __init__(self, task, obj_name, x, y, yaw, table="wood", settle_s=0.8):
        self.task, self.obj_name, self.table = task, obj_name, table
        self.spec = catalog.spec(obj_name) if obj_name else None
        self.xml = scene.build_xml(task, obj_name, x, y, yaw, table)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        self.robot = Robot(self.m)
        self.n_sub = int(round(CONTROL_DT / self.m.opt.timestep))
        self.robot.set_q(self.d, HOME)
        mujoco.mj_forward(self.m, self.d)
        self._renderers = {}
        self.containers = scene.container_list(task)
        if self.spec is not None:
            if self.spec["kind"] == "rigid":
                self._bid = self.m.body("obj").id
            else:
                f = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, "obj")
                self._v0 = int(self.m.flex_vertadr[f])
                self._vn = int(self.m.flex_vertnum[f])
        for _ in range(int(settle_s / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
        self.t = 0
        self.obj_init = self.obj_center() if self.spec is not None else None

    # ---------------- object state (ground truth, used only for scoring) ----------------
    def obj_center(self):
        if self.spec["kind"] == "rigid":
            R = self.d.xmat[self._bid].reshape(3, 3)
            return self.d.xpos[self._bid] + R[:, 0] * self.spec.get("center_x", 0.0)
        v = self.d.flexvert_xpos[self._v0:self._v0 + self._vn]
        return v.mean(axis=0).copy()

    def obj_extent(self):
        if self.spec["kind"] == "soft":
            v = self.d.flexvert_xpos[self._v0:self._v0 + self._vn]
            return (v.max(0) - v.min(0)).copy()
        return None

    def obj_yaw(self):
        if self.spec["kind"] == "rigid":
            R = self.d.xmat[self._bid].reshape(3, 3)
            return math.atan2(R[1, 0], R[0, 0])
        v = self.d.flexvert_xpos[self._v0:self._v0 + self._vn][:, :2]
        c = v - v.mean(0)
        w, U = np.linalg.eigh(c.T @ c)
        a = U[:, 1]
        return math.atan2(a[1], a[0])

    def where(self):
        """Label of the place the object ended up in."""
        p = self.obj_center()
        if p[2] < -0.03 or abs(p[0]) > 0.6 or abs(p[1]) > 0.6:
            return "lost"
        for name, c in self.containers.items():
            if c["kind"] == "cup":
                if math.hypot(p[0] - c["x"], p[1] - c["y"]) < c["radius"] and p[2] < c["height"] + 0.01:
                    return name
            else:
                a = math.radians(c["deg"])
                dx, dy = p[0] - c["x"], p[1] - c["y"]
                u = dx * math.cos(a) + dy * math.sin(a)
                v = -dx * math.sin(a) + dy * math.cos(a)
                if abs(u) < c["half"] and abs(v) < c["half"] and p[2] < c["height"] + 0.01:
                    return name
        pin = self.d.site_xpos[self.robot.site]
        if p[2] > 0.02 and np.linalg.norm(p - pin) < 0.06:
            return "held"
        return "table"

    # ---------------- stepping ----------------
    def step(self, ctrl6):
        r = self.robot
        c = np.clip(np.asarray(ctrl6, float), r.lo, r.hi)
        self.d.ctrl[r.aid] = c
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        self.t += 1

    def q(self):
        return self.robot.q(self.d)

    def grip_load(self):
        return self.robot.grip_load(self.d)

    # ---------------- rendering ----------------
    def render(self, camera="top", w=640, h=640):
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.m, h, w)
        rr = self._renderers[key]
        rr.update_scene(self.d, camera=camera)
        return rr.render().copy()

    def close(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}
