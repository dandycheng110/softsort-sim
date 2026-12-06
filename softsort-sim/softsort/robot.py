# -*- coding: utf-8 -*-
"""SO-101 helpers: joint bookkeeping, top-down inverse kinematics, gripper width model."""
import math

import mujoco
import numpy as np

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL = ARM + ["gripper"]

# Folded "rest" pose: arm tucked up and back so the top camera sees the whole fan.
HOME = np.array([0.0, -1.56, -1.66, 0.0, 0.0, 0.30])   # found by scripts/tune.py home
# IK starting posture: the Menagerie "pickup" keyframe family (elbow up, wrist bent down)
REACH = np.array([0.0, 0.0, 0.47, 1.18, 0.0, 0.30])


def reach_seeds(x, y):
    az = math.atan2(y, x - 0.0388353)
    out = []
    for pan in (az, -az):
        s = REACH.copy()
        s[0] = pan
        out.append(s)
    return out


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_err(Rt, Rc):
    """Rotation vector taking Rc to Rt (world frame)."""
    R = Rt @ Rc.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    return v / s * (2.0 * math.atan2(s, q[0]))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Robot:
    def __init__(self, m):
        self.m = m
        self.jid = [m.joint(n).id for n in ALL]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.aid = np.array([m.actuator(n).id for n in ALL])
        self.lo = np.array([m.jnt_range[j][0] for j in self.jid])
        self.hi = np.array([m.jnt_range[j][1] for j in self.jid])
        self.site = m.site("pinch").id
        self.grip_body = m.body("gripper").id
        self._d = mujoco.MjData(m)
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        self._build_gap_table()

    # ---------------- state ----------------
    def q(self, d):
        return d.qpos[self.qadr].copy()

    def set_q(self, d, q):
        d.qpos[self.qadr] = q
        d.qvel[self.dadr] = 0.0
        d.ctrl[self.aid] = q

    def grip_load(self, d):
        return float(d.actuator_force[self.aid[5]])

    # ---------------- kinematics ----------------
    def site_pose(self, q5):
        d = self._d
        d.qpos[self.qadr[:5]] = q5
        mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, p, yaw, seed, iters=150):
        """Pinch site to world point p, gripper pointing straight down, jaw-closing axis at azimuth yaw.

        Returns (q5, ok, pos_err_m, rot_err_rad)."""
        m, d = self.m, self._d
        q = np.clip(np.array(seed[:5], float), self.lo[:5], self.hi[:5])
        Rt = rotz(yaw)
        cols = self.dadr[:5]
        w = 0.05
        ep = er = None
        for _ in range(iters):
            d.qpos[self.qadr[:5]] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = np.asarray(p) - d.site_xpos[self.site]
            er = rot_err(Rt, d.site_xmat[self.site].reshape(3, 3))
            if np.linalg.norm(ep) < 5e-5 and np.linalg.norm(er) < 5e-4:
                break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.site)
            J = np.vstack([self._jacp[:, cols], w * self._jacr[:, cols]])
            e = np.concatenate([ep, w * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo[:5], self.hi[:5])
        pe, re_ = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        return q, (pe < 1.5e-3 and re_ < 0.03), pe, re_

    def ik_best(self, p, yaw, seed, period=math.pi):
        """Try yaw and its symmetric equivalents; keep the reachable one closest to the seed's wrist roll."""
        cands = []
        k = 1 if period <= 0 else max(1, int(round(2 * math.pi / period)))
        yaws = [yaw + i * (2 * math.pi / k) for i in range(k)] if period > 0 else \
            [yaw + i * math.pi / 4 for i in range(8)]
        for yy in yaws:
            for s in [seed] + reach_seeds(p[0], p[1]):
                q, ok, pe, re_ = self.ik(p, yy, s)
                if ok:
                    cost = abs(wrap(q[4] - seed[4])) + 0.2 * np.linalg.norm(q[:4] - np.asarray(seed[:4]))
                    cands.append((cost, wrap(yy), q, pe, re_))
                    break
        if not cands:
            return None
        cands.sort(key=lambda c: c[0])
        _, yy, q, pe, re_ = cands[0]
        return {"q": q, "yaw": yy, "pos_err": pe, "rot_err": re_}

    # ---------------- gripper width model ----------------
    def _has(self, name):
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0

    def _face_x_at(self, gname, sign, zp=-0.092):
        """x (gripper frame) of a box geom's inner face plane at height zp (gripper frame)."""
        m, d = self.m, self._d
        gid = m.geom(gname).id
        Rg = d.xmat[self.grip_body].reshape(3, 3)
        pg = d.xpos[self.grip_body]
        c = Rg.T @ (d.geom_xpos[gid] - pg)
        R = Rg.T @ d.geom_xmat[gid].reshape(3, 3)
        n = R[:, 0] * sign                       # face normal pointing at the other jaw
        f = c + n * m.geom_size[gid][0]          # a point on the face
        # face plane: n . (p - f) = 0 ; solve for x at y=0, z=zp
        if abs(n[0]) < 1e-9:
            return f[0]
        return f[0] - (n[1] * (0.0 - f[1]) + n[2] * (zp - f[2])) / n[0]

    def _jaw_points(self, phi):
        """Moving-jaw inner face x at pinch height (gripper-body frame) for gripper angle phi."""
        m, d = self.m, self._d
        d.qpos[self.qadr[5]] = phi
        mujoco.mj_kinematics(m, d)
        if self._has("pad_moving"):
            return self._face_x_at("pad_moving", -1.0)
        Rg = d.xmat[self.grip_body].reshape(3, 3)
        pg = d.xpos[self.grip_body]
        pts = []
        for n in ("moving_jaw_box2", "moving_jaw_box3"):
            gid = m.geom(n).id
            c = d.geom_xpos[gid]
            R = d.geom_xmat[gid].reshape(3, 3)
            face = c - R[:, 0] * m.geom_size[gid][0]
            pts.append(Rg.T @ (face - pg))
        (x1, _, z1), (x2, _, z2) = pts
        zp = -0.092
        t = (zp - z1) / (z2 - z1) if abs(z2 - z1) > 1e-9 else 0.0
        return x1 + t * (x2 - x1)

    def _build_gap_table(self):
        m = self.m
        mujoco.mj_kinematics(m, self._d)
        if self._has("pad_fixed"):
            xf = self._face_x_at("pad_fixed", +1.0)
        else:
            # fixed jaw inner face at pinch height (boxes 4 and 5, +x faces)
            fx = []
            for n in ("fixed_jaw_box4", "fixed_jaw_box5"):
                gid = m.geom(n).id
                fx.append((m.geom_pos[gid][0] + m.geom_size[gid][0], m.geom_pos[gid][2]))
            (xa, za), (xb, zb) = fx
            zp = -0.092
            xf = xa + (zp - za) / (zb - za) * (xb - xa)
        self.fixed_face_x = xf
        phis = np.linspace(self.lo[5], self.hi[5], 121)
        gaps = np.array([self._jaw_points(p) - xf for p in phis])
        self.gap_phi, self.gap_w = phis, gaps

    def gap(self, phi):
        return float(np.interp(phi, self.gap_phi, self.gap_w))

    def phi_for_gap(self, w):
        """Gripper angle giving jaw gap w at the pinch height (gap is monotonic over the used range)."""
        order = np.argsort(self.gap_w)
        return float(np.interp(w, self.gap_w[order], self.gap_phi[order]))
