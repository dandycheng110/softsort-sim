# -*- coding: utf-8 -*-
"""Build the SoftSort-Sim MJCF scene around the MuJoCo Menagerie SO-101 model.

The robot description is a copy of mujoco_menagerie/robotstudio_so101 (Apache-2.0,
see assets/so101/LICENSE).  We inline so101.xml, make its meshdir absolute and add
one site ("pinch") on the fixed jaw face.  Everything else (table, containers,
cameras, the task object) is generated here.
"""
import math
import os
import re

import numpy as np

from . import catalog, textures

PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)
SO101_DIR = os.path.join(ROOT, "assets", "so101")
TEX_DIR = os.path.join(ROOT, "assets", "textures")

PINCH_LOCAL = (-0.0094, 0.0, -0.092)        # on the fixed jaw face, ~1 cm above the fingertip
FINGERTIP_BELOW_PINCH = 0.0100              # fingertip (pads / tip spheres) below the pinch site

PHYSICS_DT = 0.002
_SO101_CACHE = {}

# Soft-object contact model (tuned in scripts/tune.py; see report section "soft objects")
SOFT_CFG = {"radius": 0.001, "density": 1, "solref": "0.005 1", "pads": True, "layout": "v2", "pad_delta": 0.17, "grip_force": None}


def _so101_inner():
    if "inner" in _SO101_CACHE:
        return _SO101_CACHE["inner"]
    src = open(os.path.join(SO101_DIR, "so101.xml"), encoding="utf-8").read()
    src = re.sub(r"<\?xml[^>]*\?>", "", src)
    src = re.sub(r"^\s*<mujoco[^>]*>", "", src.strip())
    src = re.sub(r"</mujoco>\s*$", "", src)
    src = src.replace('meshdir="assets"', 'meshdir="%s"' % os.path.join(SO101_DIR, "assets"))
    anchor = re.search(r'<site[^>]*name="gripperframe"[^>]*/>', src)
    if not anchor:
        raise RuntimeError("gripperframe site not found in so101.xml")
    site = '<site group="3" name="pinch" pos="%g %g %g" size="0.002" rgba="0 1 0 1"/>' % PINCH_LOCAL
    src = src[:anchor.end()] + site + src[anchor.end():]
    _SO101_CACHE["inner"] = src
    return src


def _with_pads(src):
    """Fingertip pads (like printed parallel fingertip inserts on the real arm).

    The SO-101 moving jaw rotates, so when it closes on a small part the two faces form a
    V that opens upward and the part is squeezed out downwards ("watermelon-seeding").
    The fixed pad is vertical and the moving pad is pre-rotated 0.30 rad so the faces are
    parallel at the small-part closing angle; both stand ~1.3 mm proud of the jaw plates
    and reach the fingertip.  Soft objects also stop snagging on the thin 2 mm jaw plates."""
    fixed_pad = ('<geom name="pad_fixed" type="box" size="0.0015 0.0075 0.0164" pos="-0.0100 0 -0.0846" '
                 'euler="0 0 0" condim="6" friction="1.2 0.02 0.0005" solref="0.008 1" solimp="0.9 0.98 0.002" '
                 'priority="2" rgba="0.15 0.15 0.15 1" group="3" mass="0"/>')
    a = re.search(r'<site[^>]*name="pinch"[^>]*/>', src)
    src = src[:a.end()] + fixed_pad + src[a.end():]
    mov_pad = ('<geom name="pad_moving" type="box" size="0.0015 0.0118 0.0075" pos="-0.0102 -0.0660 0.01875" euler="0 0 %.4f" '
               'condim="6" friction="1.2 0.02 0.0005" solref="0.008 1" solimp="0.9 0.98 0.002" priority="2" '
               'rgba="0.15 0.15 0.15 1" group="3" mass="0"/>')
    mov_pad = mov_pad % (-0.219 + float(SOFT_CFG.get("pad_delta", 0.17)))
    b = re.search(r'<geom name="moving_jaw_box3"[^>]*/>', src)
    src = src[:b.end()] + mov_pad + src[b.end():]
    # the pad replaces the 1 mm "fingernail" capsule that hung 1.3 mm below the fingertip
    src = re.sub(r'(<geom name="fixed_jaw_box3"[^>]*?)/>', r'\1 contype="0" conaffinity="0"/>', src)
    return src


def _grip_force(src):
    """Optionally lower the gripper servo torque limit (official MJCF: +-2.94 N m)."""
    f = SOFT_CFG.get("grip_force")
    if not f:
        return src
    return src.replace('<position class="sts3215" name="gripper" joint="gripper" ctrlrange="-0.17453 1.74533"/>',
                       '<position class="sts3215" name="gripper" joint="gripper" ctrlrange="-0.17453 1.74533" forcerange="-%g %g"/>' % (f, f))


def _fmt(v):
    return " ".join("%.6g" % float(x) for x in v)


def _hexprism_mesh(name, r, h):
    verts = []
    for z in (-h, h):
        for k in range(6):
            a = math.pi / 6 + k * math.pi / 3
            verts += [r * math.cos(a), r * math.sin(a), z]
    return '<mesh name="%s" vertex="%s"/>' % (name, _fmt(verts))


def _geom_volume(g):
    t, s = g["type"], g["size"]
    if t == "cylinder":
        return math.pi * s[0] ** 2 * 2 * s[1]
    if t == "box":
        return 8 * s[0] * s[1] * s[2]
    if t == "hexprism":
        return 1.5 * math.sqrt(3) * s[0] ** 2 * 2 * s[1]
    raise ValueError(t)


def _rigid_xml(spec, x, y, yaw):
    assets, geoms = [], []
    vols = [_geom_volume(g) for g in spec["geoms"]]
    vtot = sum(vols)
    # body origin is placed so that the grasp centre (center_x along body x) lands on (x, y)
    cx = spec.get("center_x", 0.0)
    ox = x - cx * math.cos(yaw)
    oy = y - cx * math.sin(yaw)
    mat = ' material="metal"' if spec.get("metal") else ""
    for i, (g, v) in enumerate(zip(spec["geoms"], vols)):
        m = spec["mass"] * v / vtot
        # condim 6 adds rolling resistance: without it a screw lying on its side (head wider than the
        # shank) keeps rolling in circles at ~6 mm/s and is gone by the time the arm arrives.
        common = 'pos="%s" euler="%s" mass="%.6g" rgba="%s" friction="1 0.005 0.0003" condim="6" solref="0.005 1"%s' % (
            _fmt(g["pos"]), _fmt(g["euler"]), m, _fmt(spec["rgba"]), mat)
        if g["type"] == "hexprism":
            # visual: exact hex prism mesh (no collision).  collision: cylinder between the
            # across-flats and across-corners radius.  A flat convex mesh resting on the table
            # only produced 2 contact points and sank 2.7 mm (found while debugging the nut).
            mname = "obj_hex%d" % i
            assets.append(_hexprism_mesh(mname, g["size"][0], g["size"][1]))
            geoms.append('<geom name="obj_v%d" type="mesh" mesh="%s" pos="%s" euler="%s" rgba="%s" contype="0" '
                         'conaffinity="0" group="1" mass="0"%s/>' % (i, mname, _fmt(g["pos"]), _fmt(g["euler"]),
                                                                     _fmt(spec["rgba"]), mat))
            rc = 0.933 * g["size"][0]
            geoms.append('<geom name="obj_g%d" type="cylinder" size="%.6g %.6g" %s rgba="0 0 0 0"/>'
                         % (i, rc, g["size"][1], common.replace('rgba="%s"' % _fmt(spec["rgba"]), 'group="3"')))
        else:
            geoms.append('<geom name="obj_g%d" type="%s" size="%s" %s/>' % (i, g["type"], _fmt(g["size"]), common))
    body = ('<body name="obj" pos="%.6f %.6f %.6f" euler="0 0 %.6f"><freejoint name="obj_free"/>%s</body>'
            % (ox, oy, spec["z0"], yaw, "".join(geoms)))
    return "".join(assets), body


def _soft_xml(spec, x, y, yaw):
    cnt, sp = list(spec["count"]), list(spec["spacing"])
    k = int(SOFT_CFG.get("density", 1))
    if k > 1:   # same size, denser surface sampling (more collision points, same 8 trilinear DOFs)
        size = [(c - 1) * s_ for c, s_ in zip(cnt, sp)]
        cnt = [(c - 1) * k + 1 for c in cnt]
        sp = [sz / (c - 1) for sz, c in zip(size, cnt)]
    h = (cnt[2] - 1) * sp[2]
    rad = min(float(SOFT_CFG.get("radius", 0.001)), 0.45 * min(sp))   # MuJoCo needs spacing > 2*radius
    z = h / 2.0 + rad + 0.0005
    return ('<flexcomp name="obj" type="%s" count="%d %d %d" spacing="%s" pos="%.6f %.6f %.6f" euler="0 0 %.6f" '
            'dim="3" radius="%.4g" rgba="%s" mass="%.6g" dof="trilinear">'
            '<elasticity young="%.6g" poisson="%.4g" damping="%.6g"/>'
            '<contact condim="4" solref="%s" friction="1 0.005 0.0001" selfcollide="none" internal="false"/>'
            '</flexcomp>') % (spec["type"], cnt[0], cnt[1], cnt[2], _fmt(sp), x, y, z, yaw, rad, _fmt(spec["rgba"]),
                              spec["mass"], spec["young"], spec["poisson"], spec["damping"], SOFT_CFG.get("solref", "0.005 1"))


def _cup_xml(name, c):
    out = []
    R, H, t = c["radius"], c["height"], 0.003
    n = 14
    half_w = (R + t) * math.tan(math.pi / n) + 0.0008
    for k in range(n):
        a = 2 * math.pi * k / n
        px, py = c["x"] + (R + t / 2) * math.cos(a), c["y"] + (R + t / 2) * math.sin(a)
        out.append('<geom name="%s_w%d" type="box" size="%.4f %.4f %.4f" pos="%.5f %.5f %.5f" euler="0 0 %.5f" rgba="%s"/>'
                   % (name, k, t / 2, half_w, H / 2, px, py, H / 2, a, _fmt(c["rgba"])))
    out.append('<geom name="%s_floor" type="cylinder" size="%.4f 0.0015" pos="%.5f %.5f 0.0015" rgba="%s"/>'
               % (name, R + t, c["x"], c["y"], _fmt(c["rgba"])))
    return "".join(out)


def _box_xml(name, c):
    s, H, t = c["half"], c["height"], 0.003
    a = math.radians(c["deg"])
    out = []
    for k, (dx, dy, sx, sy) in enumerate(((s + t / 2, 0, t / 2, s + t), (-s - t / 2, 0, t / 2, s + t),
                                          (0, s + t / 2, s + t, t / 2), (0, -s - t / 2, s + t, t / 2))):
        px = c["x"] + dx * math.cos(a) - dy * math.sin(a)
        py = c["y"] + dx * math.sin(a) + dy * math.cos(a)
        out.append('<geom name="%s_w%d" type="box" size="%.4f %.4f %.4f" pos="%.5f %.5f %.5f" euler="0 0 %.5f" rgba="%s"/>'
                   % (name, k, sx, sy, H / 2, px, py, H / 2, a, _fmt(c["rgba"])))
    out.append('<geom name="%s_floor" type="box" size="%.4f %.4f 0.0015" pos="%.5f %.5f 0.0015" euler="0 0 %.5f" rgba="%s"/>'
               % (name, s + t, s + t, c["x"], c["y"], a, _fmt(c["rgba"])))
    return "".join(out)


def _look_xyaxes(pos, target, up=(0, 0, 1)):
    p, t, u = np.array(pos, float), np.array(target, float), np.array(up, float)
    f = t - p
    f /= np.linalg.norm(f)
    xc = np.cross(f, u)
    xc /= np.linalg.norm(xc)
    zc = -f
    yc = np.cross(zc, xc)
    return _fmt(list(xc) + list(yc))


CAMERAS = {
    # top-down camera over the fan; image up = robot forward (+x), image right = robot right (-y)
    "top": {"pos": (0.18, 0.0, 0.55), "xyaxes": "0 -1 0 1 0 0", "fovy": 45},
    "front": {"pos": (0.62, 0.0, 0.33), "target": (0.12, 0.0, 0.03), "fovy": 45},
    "side": {"pos": (0.17, -0.60, 0.30), "target": (0.13, 0.0, 0.03), "fovy": 45},
}


def build_xml(task, obj_name, x, y, yaw, table="wood", extra_objects=()):
    """Return the full MJCF string.  task in {"A","B","none"}; obj_name may be None (empty scene)."""
    tex = textures.ensure(TEX_DIR)
    layout = container_list(task)
    obj_assets, obj_body = "", ""
    if obj_name:
        sp = catalog.spec(obj_name)
        if sp["kind"] == "rigid":
            obj_assets, obj_body = _rigid_xml(sp, x, y, yaw)
        else:
            obj_body = _soft_xml(sp, x, y, yaw)
    cont = []
    for name, c in layout.items():
        cont.append(_cup_xml(name, c) if c["kind"] == "cup" else _box_xml(name, c))
    cams = []
    for name, c in CAMERAS.items():
        if "xyaxes" in c:
            cams.append('<camera name="%s" pos="%s" xyaxes="%s" fovy="%g"/>' % (name, _fmt(c["pos"]), c["xyaxes"], c["fovy"]))
        else:
            cams.append('<camera name="%s" pos="%s" xyaxes="%s" fovy="%g"/>'
                        % (name, _fmt(c["pos"]), _look_xyaxes(c["pos"], c["target"]), c["fovy"]))
    if table == "wood":
        tex_xml = '<texture name="tabletex" type="2d" file="%s"/>' % tex["wood"]
        mat_xml = '<material name="tablemat" texture="tabletex" texuniform="true" texrepeat="2.5 2.5" specular="0.1" shininess="0.1"/>'
    elif table.startswith("dr"):
        cols = [(0.62, 0.62, 0.64), (0.35, 0.36, 0.40), (0.86, 0.84, 0.78), (0.55, 0.42, 0.30),
                (0.30, 0.45, 0.35), (0.70, 0.60, 0.45), (0.45, 0.50, 0.62), (0.92, 0.92, 0.92)]
        c = cols[int(table[2:]) % len(cols)]
        tex_xml = '<texture name="tabletex" type="2d" builtin="flat" width="64" height="64" rgb1="%s" mark="random" random="0.03" markrgb="%s"/>' % (
            _fmt(c), _fmt([max(0.0, v - 0.08) for v in c]))
        mat_xml = '<material name="tablemat" texture="tabletex" texuniform="true" texrepeat="8 8" specular="0.1" shininess="0.1"/>'
    elif table == "cloth":
        tex_xml = '<texture name="tabletex" type="2d" file="%s"/>' % tex["cloth"]
        mat_xml = '<material name="tablemat" texture="tabletex" texuniform="true" texrepeat="4.2 4.2" specular="0.05" shininess="0.05"/>'
    else:
        raise ValueError(table)
    xml = """<mujoco model="softsort">
%s
<option timestep="%g" integrator="implicitfast" cone="elliptic" impratio="10" iterations="30" ls_iterations="30"/>
<visual><global offwidth="1280" offheight="1280"/><quality shadowsize="2048" offsamples="4"/>
<headlight diffuse="0.55 0.55 0.55" ambient="0.32 0.32 0.32" specular="0 0 0"/></visual>
<asset>%s%s<material name="metal" specular="0.9" shininess="0.85" reflectance="0.12"/>%s</asset>
<worldbody>
<light name="sun" pos="0.15 0.1 1.2" dir="0 -0.1 -1" directional="true" diffuse="0.55 0.55 0.55" castshadow="true"/>
<geom name="table" type="box" pos="0.12 0 -0.02" size="0.45 0.42 0.02" material="tablemat" friction="0.8 0.005 0.0001"/>
%s
%s
%s
</worldbody>
</mujoco>""" % (_grip_force(_with_pads(_so101_inner()) if SOFT_CFG.get("pads") else _so101_inner()), PHYSICS_DT, tex_xml, mat_xml, obj_assets, "".join(cams), "".join(cont), obj_body)
    return xml


def container_list(task):
    lay = catalog.LAYOUTS_V1 if SOFT_CFG.get("layout") == "v1" else catalog.LAYOUTS
    return lay.get(task, {})
