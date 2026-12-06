# -*- coding: utf-8 -*-
"""Record the exact software / hardware / model fingerprints of the evaluation run -> ENV.json."""
import hashlib, json, os, platform, sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out, act_a, act_b, clf = sys.argv[1:5]
    import torch, mujoco, numpy, lerobot, transformers
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
        "mujoco": mujoco.__version__, "lerobot": lerobot.__version__, "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "act_A": {"path": act_a, "model_sha256": sha(os.path.join(act_a, "model.safetensors"))},
        "act_B": {"path": act_b, "model_sha256": sha(os.path.join(act_b, "model.safetensors"))},
        "crop_classifier_sha256": sha(clf),
    }
    for k in ("act_A", "act_B"):
        cfg = json.load(open(os.path.join(env[k]["path"], "train_config.json")))
        env[k]["steps"] = cfg.get("steps")
        env[k]["seed"] = cfg.get("seed")
        env[k]["batch_size"] = cfg.get("batch_size")
        env[k]["dataset"] = cfg.get("dataset", {}).get("repo_id")
    json.dump(env, open(out, "w"), indent=1, sort_keys=True)
    print(json.dumps(env)[:600])


if __name__ == "__main__":
    main()
