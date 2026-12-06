# -*- coding: utf-8 -*-
"""Register every object model with K photos on the wood table (seeds 300000+), then
compare zero-shot text prompts with exemplar queries on held-out photos (seeds 310000+).

  python3 scripts/build_exemplars.py OUT_DIR [K] [N_VAL]
"""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from softsort import catalog, perception
from softsort.env import Env


def photo(task, obj, seed, table):
    rng = np.random.default_rng(seed)
    r, dg, yaw = float(rng.uniform(*catalog.FAN["r"])), float(rng.uniform(*catalog.FAN["deg"])), float(rng.uniform(-math.pi, math.pi))
    x, y = catalog.polar(r, dg)
    env = Env(task, obj, x, y, yaw, table=table)
    img = env.render("top", perception.IMG, perception.IMG)
    c = env.obj_center()
    env.close()
    return img, (float(c[0]), float(c[1]))


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    NV = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    owl = perception.Owl("cuda")
    refs = {}
    for task in ("A", "B"):
        for table in ("wood", "cloth"):
            e = Env(task, None, 0, 0, 0, table=table); refs[(task, table)] = e.render("top", perception.IMG, perception.IMG); e.close()
    photos = []
    for task, kind in (("A", "rigid"), ("B", "soft")):
        for k, obj in enumerate(catalog.names(kind=kind)):
            for i in range(K):
                img, _ = photo(task, obj, 300000 + 100 * k + i + (0 if task == "A" else 5000), "wood")
                photos.append((obj, img, refs[(task, "wood")]))
    bank, used = perception.ExemplarBank.build(owl, photos)
    bank.save(os.path.join(out, "exemplars.npz"))
    res = []
    for task, kind in (("A", "rigid"), ("B", "soft")):
        for k, obj in enumerate(catalog.names(kind=kind)):
            for table in ("wood", "cloth"):
                for i in range(NV):
                    seed = 310000 + 100 * k + i + (0 if task == "A" else 5000) + (0 if table == "wood" else 50)
                    img, c = photo(task, obj, seed, table)
                    for mode in ("text", "exemplar", "region"):
                        owl.bank = bank
                        if mode == "region":
                            det = perception.detect_region(owl, img, refs[(task, table)], task)
                        else:
                            det = perception.detect(owl, img, task, mode=mode)
                        rec = {"obj": obj, "table": table, "mode": mode, "seed": seed, "found": det["found"]}
                        if det["found"]:
                            rec.update({"cls": det["class"], "ok": det["class"] == obj, "score": det["det_score"],
                                        "margin": det["margin"], "food_prob": det["food_prob"]})
                        res.append(rec)
    summ = {}
    for mode in ("text", "exemplar", "region"):
        for table in ("wood", "cloth"):
            rr = [r for r in res if r["mode"] == mode and r["table"] == table]
            summ["%s_%s" % (mode, table)] = "%d/%d" % (sum(r.get("ok", False) for r in rr), len(rr))
    per = {}
    for obj in catalog.names():
        rr = [r for r in res if r["obj"] == obj and r["mode"] == "region"]
        per[obj] = "%d/%d" % (sum(r.get("ok", False) for r in rr), len(rr))
    json.dump({"K": K, "used": used, "summary": summ, "per_object_exemplar": per, "results": res},
              open(os.path.join(out, "exemplar_eval.json"), "w"), indent=1)
    print(json.dumps({"used": used, "summary": summ, "per_object_exemplar": per}))


if __name__ == "__main__":
    main()
