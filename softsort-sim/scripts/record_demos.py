# -*- coding: utf-8 -*-
"""Record scripted demonstrations into a LeRobotDataset (v3 format, no video, state-only).

  python3 scripts/record_demos.py A  OUT_ROOT  [n_per_object]
  python3 scripts/record_demos.py B  OUT_ROOT  [n_per_object]

Demonstration seeds start at 100000 (task A) / 200000 (task B); calibration and test seeds
are elsewhere (see configs/protocol.json), so no test pose is ever shown to the policy.
Only demonstrations that end with the object in the intended container are kept.
"""
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from softsort import catalog, expert, scene
from softsort.env import Env
from softsort.policy_act import ENV_STATE_NAMES, OBS_NAMES, STATE_NAMES, T_ATTEMPT, env_state

SEED0 = {"A": 100000, "B": 200000}
NOISE = {"q": 0.005}   # rad, on the conditioning vector only


def sample_pose(rng):
    r = float(rng.uniform(*catalog.FAN["r"]))
    dg = float(rng.uniform(*catalog.FAN["deg"]))
    yaw = float(rng.uniform(-math.pi, math.pi))
    return r, dg, yaw


def one(args):
    task, obj, seed = args
    rng = np.random.default_rng(seed)
    r, dg, yaw = sample_pose(rng)
    x, y = catalog.polar(r, dg)
    env = Env(task, obj, x, y, yaw)
    sp = env.spec
    lay = scene.container_list(task)
    if task == "A":
        dname = "cup"
    else:
        dname = "confirm" if rng.uniform() < 0.2 else ("food" if sp["food"] else "nonfood")
    d = lay[dname]
    g = expert.gt_request(env)
    pl = expert.plan(env.robot, g, (d["x"], d["y"]))
    if not pl["ok"]:
        return {"seed": seed, "obj": obj, "ok": False, "reason": pl["reason"]}
    expert.apply_grip_force(env, pl["info"]["grip_force"])
    es = env_state(pl["info"]) + rng.normal(0, NOISE["q"], size=13).astype(np.float32)
    states, actions = [], []
    for t, (ph, a) in enumerate(pl["steps"]):
        states.append(np.concatenate([env.q(), [t / T_ATTEMPT]]).astype(np.float32))
        actions.append(np.asarray(a, np.float32))
        env.step(a)
    where = env.where()
    ok = where == dname
    env.close()
    return {"seed": seed, "obj": obj, "ok": ok, "where": where, "dest": dname, "r": r, "deg": dg, "yaw": yaw,
            "states": np.stack(states), "actions": np.stack(actions), "env_state": es}


def main():
    task, root = sys.argv[1], sys.argv[2]
    n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    objs = catalog.names(kind="rigid" if task == "A" else "soft", split="train")
    jobs = []
    for k, o in enumerate(objs):
        for i in range(n_per):
            jobs.append((task, o, SEED0[task] + k * 1000 + i))
    t0 = time.time()
    with mp.get_context("fork").Pool(12) as pool:
        res = pool.map(one, jobs, chunksize=1)
    t_sim = time.time() - t0
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if os.path.exists(root):
        shutil.rmtree(root)
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": OBS_NAMES},
        "observation.environment_state": {"dtype": "float32", "shape": (13,), "names": ENV_STATE_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": STATE_NAMES},
    }
    ds = LeRobotDataset.create(repo_id="local/softsort_%s" % task, fps=20, features=features, root=root,
                               robot_type="so101_sim", use_videos=False)
    kept = []
    for rr in res:
        if not rr["ok"]:
            continue
        for t in range(len(rr["actions"])):
            ds.add_frame({"observation.state": rr["states"][t], "observation.environment_state": rr["env_state"],
                          "action": rr["actions"][t], "task": "softsort task %s" % task})
        ds.save_episode()
        kept.append({k: rr[k] for k in ("seed", "obj", "dest", "r", "deg", "yaw")})
    ds.finalize()
    summary = {"task": task, "requested": len(jobs), "kept": len(kept), "sim_seconds": round(t_sim, 1),
               "dropped": [{k: rr.get(k) for k in ("seed", "obj", "where", "reason")} for rr in res if not rr["ok"]],
               "per_object": {o: sum(1 for k in kept if k["obj"] == o) for o in objs},
               "episodes": kept, "noise": NOISE}
    json.dump(summary, open(root + "_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("episodes", "dropped")}))


if __name__ == "__main__":
    main()
