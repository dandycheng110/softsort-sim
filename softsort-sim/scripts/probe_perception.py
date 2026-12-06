# -*- coding: utf-8 -*-
"""OWLv2 on the simulated top camera: one image per object (wood table) + timing on ROCm."""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from PIL import Image
from softsort import catalog, perception
from softsort.env import Env

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
import torch
t0 = time.time(); owl = perception.Owl("cuda"); t_load = time.time() - t0
refs = {}
res = []
rng = np.random.default_rng(5)
for task, kind in (("A", "rigid"), ("B", "soft")):
    for table in ("wood", "cloth"):
        e0 = Env(task, None, 0, 0, 0, table=table); refs[(task, table)] = e0.render("top", 960, 960); e0.close()
    for obj in catalog.names(kind=kind):
        for table in ("wood", "cloth"):
            r, dg, yaw = float(rng.uniform(0.14, 0.22)), float(rng.uniform(-30, 30)), float(rng.uniform(-3, 3))
            x, y = catalog.polar(r, dg)
            env = Env(task, obj, x, y, yaw, table=table)
            img = env.render("top", 960, 960)
            t1 = time.time(); det = perception.detect(owl, img, task); dt = time.time() - t1
            rec = {"obj": obj, "table": table, "found": det["found"], "t": round(dt, 3)}
            if det["found"]:
                o = perception.outline(img, refs[(task, table)], det["box_px"])
                c = env.obj_center()
                rec.update({"cls": det["class"], "score": round(det["det_score"], 3), "margin": round(det["margin"], 3),
                            "food": round(det["food_prob"], 3)})
                if o:
                    rec.update({"err_mm": round(1000 * math.hypot(o["x"] - c[0], o["y"] - c[1]), 1),
                                "w_mm": round(o["len_minor"] * 1000, 1)})
            res.append(rec)
            if table == "wood":
                Image.fromarray(img[160:800, 160:800]).save(os.path.join(out, "top_%s.png" % obj))
            env.close()
json.dump({"load_s": round(t_load, 2), "device": torch.cuda.get_device_name(0), "hip": torch.version.hip, "res": res},
          open(os.path.join(out, "perception_probe.json"), "w"), indent=1)
for r_ in res:
    print(json.dumps(r_))
