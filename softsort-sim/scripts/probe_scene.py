# -*- coding: utf-8 -*-
"""First integration probe: compile, home pose, gripper width model, reachability, expert episodes."""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from PIL import Image
from softsort import catalog, scene
from softsort.env import Env
from softsort.robot import HOME
from softsort import expert

OUT = sys.argv[1] if len(sys.argv) > 1 else "probe_out"
os.makedirs(OUT, exist_ok=True)
log = {}

t0 = time.time(); e = Env("A", None, 0, 0, 0); log["compile_s_first"] = round(time.time() - t0, 3)
t0 = time.time(); e = Env("A", None, 0, 0, 0); log["compile_s_second"] = round(time.time() - t0, 3)
r = e.robot
p, R = r.site_pose(HOME[:5]); log["home_pinch"] = np.round(p, 4).tolist()
Image.fromarray(e.render("top", 640, 640)).save(OUT + "/home_top.png")
Image.fromarray(e.render("front", 640, 480)).save(OUT + "/home_front.png")
log["gap_mm"] = {"%.2f" % ph: round(r.gap(ph) * 1000, 1) for ph in np.linspace(r.lo[5], r.hi[5], 9)}
log["fixed_face_x"] = r.fixed_face_x
# reachability on the fan grid (pinch z 0.012) and container drop points (carry height)
reach = {}
for rr in catalog.FAN_SWEEP_R + (0.245,):
    row = ""
    for dg in (-52,) + catalog.FAN_SWEEP_DEG + (52,):
        x, y = catalog.polar(rr, dg)
        res = r.ik_best((x, y, 0.012), math.radians(dg) + math.pi / 2, HOME, period=math.pi)
        row += "#" if res else "."
    reach["r%.3f" % rr] = row
log["reach_fan"] = reach
cont = {}
for task in ("A", "B"):
    for name, c in catalog.LAYOUTS[task].items():
        res = r.ik_best((c["x"], c["y"], expert.CARRY_Z), 0.0, HOME, period=0)
        res2 = r.ik_best((c["x"], c["y"], expert.DROP_Z), 0.0, HOME, period=0)
        cont["%s_%s" % (task, name)] = [bool(res), bool(res2)]
log["reach_containers"] = cont
e.close()

# expert episodes
eps = []
cases = [("A", "screw_m6x10", 0.18, 0.0, 0.3), ("A", "wood_cube", 0.17, 20.0, 0.5), ("A", "aa_battery", 0.20, -25.0, 1.0),
         ("A", "hex_nut_m10", 0.15, 10.0, 0.2), ("A", "bottle_cap", 0.19, -10.0, 0.0),
         ("B", "sponge", 0.18, 0.0, 0.4), ("B", "tea_bag", 0.17, 15.0, -0.3), ("B", "pom_pom", 0.19, -15.0, 0.0),
         ("B", "paper_ball", 0.16, 25.0, 0.0)]
for k, (task, obj, rr, dg, yaw) in enumerate(cases):
    x, y = catalog.polar(rr, dg)
    t0 = time.time()
    env = Env(task, obj, x, y, yaw)
    tc = time.time() - t0
    g = expert.gt_request(env)
    sp = catalog.spec(obj)
    if task == "A":
        dest = catalog.LAYOUTS["A"]["cup"]
    else:
        dest = catalog.LAYOUTS["B"]["food" if sp["food"] else "nonfood"]
    pl = expert.plan(env.robot, g, (dest["x"], dest["y"]))
    rec = {"task": task, "obj": obj, "r": rr, "deg": dg, "compile_s": round(tc, 3), "plan_ok": pl["ok"]}
    if not pl["ok"]:
        rec["reason"] = pl["reason"]; eps.append(rec); print(json.dumps(rec), flush=True); continue
    z0 = env.obj_center()[2]
    t1 = time.time(); lifted = None; loads = {}
    frames = []
    for i, (ph, a) in enumerate(pl["steps"]):
        env.step(a)
        if ph == "hold":
            loads["hold"] = round(env.grip_load(), 3); loads["phi_hold"] = round(env.q()[5], 4)
        if ph == "lift" and pl["steps"][i + 1][0] != "lift":
            lifted = round(float(env.obj_center()[2] - z0), 4)
        if k in (0, 5) and i % 8 == 0:
            frames.append(env.render("front", 320, 240))
    rec.update({"sim_s": round(time.time() - t1, 3), "lift_dz": lifted, "where": env.where(), "loads": loads,
                "phi_close": round(pl["info"]["phi_close"], 4), "phi_open": round(pl["info"]["phi_open"], 4)})
    if env.spec["kind"] == "soft":
        rec["extent"] = np.round(env.obj_extent(), 4).tolist()
    if frames:
        Image.fromarray(np.concatenate([np.concatenate(frames[j:j + 6], 1) for j in range(0, 24, 6)], 0)).save(OUT + "/strip_%s.png" % obj)
    eps.append(rec)
    print(json.dumps(rec), flush=True)
    env.close()
log["episodes"] = eps
json.dump(log, open(OUT + "/probe.json", "w"), indent=1)
print("SUMMARY", json.dumps({k: v for k, v in log.items() if k != "episodes"}), flush=True)
