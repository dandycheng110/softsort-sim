# -*- coding: utf-8 -*-
"""Check that this machine can rerun the SoftSort-Sim exam on its AMD GPU.

  python3 check_env.py SOFTSORT_SIM_DIR OUT_JSON

Prints one line per check and writes everything to OUT_JSON.
Exit code 0 = all required checks passed, 1 = something is missing.
Nothing is installed or changed; it only imports, renders one tiny frame and loads the models.
"""
import hashlib
import json
import os
import platform
import socket
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Fingerprints of the files the published results were made with (results/ENV.json).
EXPECTED = {
    "models/act_A/model.safetensors": "2c3b8906ff5e3dfe3c6a2ec0da0bdf05ef1bec67cfe7ee4e106880f183d5b941",
    "models/act_B/model.safetensors": "fd20e101a4135dfb9a6cb4c5cba6115752c5d00024fa2d40d4c00c7bce908195",
    "models/crop_classifier/cropnet.pt": "acbbc0e7ac8b0bb2ca9cc8ef8571dc502791fc72debf5ba55999d7d698f0831f",
    "configs/gate.json": "1fda5f1e3f59535068a92ed49c018dcf7e692db9c6cf987d2139820d0e72b400",
    "configs/protocol.json": "97b68a06ee723e2744355001c543012695ef563be63b030d3a60e8a3416294c3",
}
# Versions used on the cloud run.  A different version is reported, not treated as a failure.
CLOUD = {"python": "3.12.3", "torch": "2.9.1+rocm7.13.0", "mujoco": "3.9.0", "lerobot": "0.5.0", "numpy": "2.2.6"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    root, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    sys.path.insert(0, root)
    rep = {"hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version.split()[0],
           "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "checks": {}, "versions": {}}
    ok = True

    def mark(name, passed, detail, required=True):
        nonlocal ok
        rep["checks"][name] = {"pass": bool(passed), "detail": detail, "required": required}
        if required and not passed:
            ok = False
        print("[%s] %s: %s" % ("OK " if passed else ("NG " if required else "-- "), name, detail), flush=True)

    print("host %s | %s | python %s" % (rep["hostname"], rep["platform"], rep["python"]), flush=True)

    # 1. packages
    mods = {}
    for name in ("torch", "mujoco", "numpy", "scipy", "PIL", "lerobot"):
        try:
            m = __import__(name)
            mods[name] = m
            rep["versions"][name] = getattr(m, "__version__", "?")
            mark("import " + name, True, rep["versions"][name])
        except Exception as e:  # noqa: BLE001
            rep["versions"][name] = None
            mark("import " + name, False, "%s: %s" % (type(e).__name__, e))
    for k, v in CLOUD.items():
        have = rep["python"] if k == "python" else rep["versions"].get(k)
        if have is not None and have != v:
            print("     note: %s is %s here, %s on the cloud run" % (k, have, v), flush=True)

    # 2. GPU
    torch = mods.get("torch")
    if torch is not None:
        try:
            avail = torch.cuda.is_available()
            rep["hip"] = torch.version.hip
            rep["gpu"] = torch.cuda.get_device_name(0) if avail else None
            mark("AMD GPU (ROCm)", avail and bool(torch.version.hip),
                 "hip=%s gpu=%s" % (torch.version.hip, rep["gpu"]))
            if avail:
                a = torch.randn(1024, 1024, device="cuda")
                torch.cuda.synchronize()
                t0 = time.time()
                (a @ a).sum().item()
                torch.cuda.synchronize()
                mark("GPU matmul", True, "%.3f s" % (time.time() - t0), required=False)
        except Exception as e:  # noqa: BLE001
            mark("AMD GPU (ROCm)", False, "%s: %s" % (type(e).__name__, e))

    # 3. offscreen rendering (the exam renders camera images for perception)
    mujoco = mods.get("mujoco")
    if mujoco is not None:
        try:
            m = mujoco.MjModel.from_xml_string(
                "<mujoco><worldbody><light pos='0 0 1'/><geom type='box' size='.1 .1 .1'/></worldbody></mujoco>")
            d = mujoco.MjData(m)
            r = mujoco.Renderer(m, 64, 64)
            mujoco.mj_forward(m, d)
            r.update_scene(d)
            img = r.render()
            mark("MuJoCo render (MUJOCO_GL=%s)" % os.environ.get("MUJOCO_GL"), img.shape == (64, 64, 3), str(img.shape))
        except Exception as e:  # noqa: BLE001
            mark("MuJoCo render (MUJOCO_GL=%s)" % os.environ.get("MUJOCO_GL"), False, "%s: %s" % (type(e).__name__, e))

    # 4. file fingerprints
    rep["sha256"] = {}
    for rel, want in EXPECTED.items():
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            mark("file " + rel, False, "missing")
            continue
        got = sha(p)
        rep["sha256"][rel] = got
        mark("file " + rel, got == want, "sha256 matches" if got == want else "sha256 differs: " + got)

    # 5. load the trained models on the GPU and run one step
    if torch is not None and mods.get("lerobot") is not None and torch.cuda.is_available():
        try:
            import numpy as np
            from softsort import perception
            from softsort.policy_act import ActRunner
            for k in ("A", "B"):
                run = ActRunner(os.path.join(root, "models", "act_" + k), "cuda")
                run.reset()
                a = run.step(np.zeros(6, np.float32), np.zeros(13, np.float32), 0)
                mark("ACT %s load + 1 step" % k, a.shape == (6,), "action shape %s" % (a.shape,))
            perception.CropClassifier(os.path.join(root, "models", "crop_classifier", "cropnet.pt"), "cuda")
            mark("object classifier load", True, "ok")
        except Exception as e:  # noqa: BLE001
            mark("model load", False, "%s: %s" % (type(e).__name__, e))
    else:
        mark("model load", False, "skipped (needs torch with a GPU and lerobot)")

    rep["all_required_pass"] = ok
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True, ensure_ascii=False)
    print("RESULT: %s  (saved %s)" % ("ALL REQUIRED CHECKS PASS" if ok else "SOME CHECKS FAILED", out), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
