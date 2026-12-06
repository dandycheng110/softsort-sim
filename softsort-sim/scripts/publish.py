# -*- coding: utf-8 -*-
"""Assemble the publishable results folder (standard library only).

  python3 scripts/publish.py RAW_RESULTS_DIR OUT_DIR [extra files ...]

OUT_DIR gets: protocol.json, gate.json, episodes/<set>/<policy>_gate-<g>/*.json, metrics.json,
ENV.json (if present in RAW), any extra files, MANIFEST.json (SHA-256 of every file) and
MANIFEST.sha256 (SHA-256 of the manifest).  validate.py re-checks all of it.
"""
import glob
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from softsort import metrics  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    raw, out = sys.argv[1], sys.argv[2]
    extras = sys.argv[3:]
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    shutil.copy(os.path.join(ROOT, "configs", "protocol.json"), os.path.join(out, "protocol.json"))
    shutil.copy(os.path.join(ROOT, "configs", "gate.json"), os.path.join(out, "gate.json"))
    proto = json.load(open(os.path.join(out, "protocol.json")))
    recs = []
    for run in proto["runs"]:
        sub = os.path.join(run["set"], "%s_gate-%s" % (run["policy"], run["gate"]))
        os.makedirs(os.path.join(out, "episodes", sub), exist_ok=True)
        for ep in proto["sets"][run["set"]]:
            src = os.path.join(raw, sub, ep["id"] + ".json")
            if os.path.exists(src):
                dst = os.path.join(out, "episodes", sub, ep["id"] + ".json")
                shutil.copy(src, dst)
                recs.append(json.load(open(dst)))
    m = {"summary": metrics.summarize(recs), "sector_map": metrics.sector_map(recs),
         "n_records": len(recs)}
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1, sort_keys=True)
    for e in [os.path.join(raw, "ENV.json")] + extras:
        if os.path.exists(e):
            shutil.copy(e, os.path.join(out, os.path.basename(e)))
    files = {}
    for p in sorted(glob.glob(os.path.join(glob.escape(out), "**", "*"), recursive=True)):
        if os.path.isfile(p):
            files[os.path.relpath(p, out)] = sha256_file(p)
    json.dump({"files": files}, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1, sort_keys=True)
    open(os.path.join(out, "MANIFEST.sha256"), "w").write(sha256_file(os.path.join(out, "MANIFEST.json")) + "  MANIFEST.json\n")
    print(json.dumps({"records": len(recs), "files": len(files)}))


if __name__ == "__main__":
    main()
