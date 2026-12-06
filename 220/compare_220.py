# -*- coding: utf-8 -*-
"""Compare a rerun of the SoftSort-Sim exam with the published (cloud) results, episode by episode.

  python3 compare_220.py PUBLISHED_RESULTS_DIR RERUN_RAW_DIR [OUT_JSON]

PUBLISHED_RESULTS_DIR  softsort-sim/results  (episodes/<set>/<policy>_gate-<g>/<id>.json)
RERUN_RAW_DIR          the folder evaluate.py wrote to (<set>/<policy>_gate-<g>/<id>.json)
OUT_JSON               default: RERUN_RAW_DIR/compare_220.json

Standard library only.  Reads both folders, writes only OUT_JSON.
Exit code 0 = every episode was rerun (identical or not), 2 = some episodes are missing.
"""
import json
import os
import sys

FIELDS = ("success", "decision", "where", "n_attempts", "n_blocks", "wrong_box", "contamination", "route")
HEADLINE = ("success", "coverage", "grasp_sr", "abstain", "mis_sort", "contamination")


def load(p):
    with open(p) as f:
        return json.load(f)


def main():
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 1
    pub, new = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) == 4 else os.path.join(new, "compare_220.json")
    root = os.path.dirname(pub)  # softsort-sim/
    sys.path.insert(0, root)
    from softsort import metrics  # standard library only

    proto = load(os.path.join(pub, "protocol.json"))
    runs, devices = [], {}
    tot = {"episodes": 0, "rerun": 0, "missing": 0, "identical": 0, "success_same": 0}
    diffs, new_recs = [], []
    for run in proto["runs"]:
        sub = os.path.join(run["set"], "%s_gate-%s" % (run["policy"], run["gate"]))
        r = {"run": sub, "episodes": 0, "rerun": 0, "missing": 0, "identical": 0,
             "success_published": 0, "success_rerun": 0}
        for ep in proto["sets"][run["set"]]:
            pp = os.path.join(pub, "episodes", sub, ep["id"] + ".json")
            if not os.path.exists(pp):
                continue  # not part of the published results
            r["episodes"] += 1
            a = load(pp)
            r["success_published"] += bool(a.get("success"))
            np_ = os.path.join(new, sub, ep["id"] + ".json")
            if not os.path.exists(np_):
                r["missing"] += 1
                continue
            b = load(np_)
            new_recs.append(b)
            r["rerun"] += 1
            r["success_rerun"] += bool(b.get("success"))
            dev = b.get("device") or {}
            key = "%s | hip %s | torch %s" % (dev.get("gpu"), dev.get("hip"), dev.get("torch"))
            devices[key] = devices.get(key, 0) + 1
            changed = [k for k in FIELDS if a.get(k) != b.get(k)]
            if not changed:
                r["identical"] += 1
            else:
                diffs.append({"run": sub, "episode": ep["id"],
                              "fields": {k: [a.get(k), b.get(k)] for k in changed}})
            if bool(a.get("success")) == bool(b.get("success")):
                tot["success_same"] += 1
        for k in ("episodes", "rerun", "missing", "identical"):
            tot[k] += r[k]
        runs.append(r)

    # headline metrics, recomputed from the rerun with the same code the report used
    pub_sum = load(os.path.join(pub, "metrics.json"))["summary"]
    new_sum = metrics.summarize(new_recs) if new_recs else {}
    metric_rows = []
    for grp, vals in sorted(pub_sum.get("by_task", {}).items()):
        nv = new_sum.get("by_task", {}).get(grp, {})
        for m in HEADLINE:
            if m in vals and isinstance(vals[m], dict):
                pa = "%d/%d" % (vals[m]["k"], vals[m]["n"])
                nb = "%d/%d" % (nv[m]["k"], nv[m]["n"]) if isinstance(nv.get(m), dict) else "-"
                metric_rows.append({"group": grp, "metric": m, "published": pa, "rerun": nb, "same": pa == nb})

    res = {"published_dir": pub, "rerun_dir": new, "totals": tot, "runs": runs, "rerun_devices": devices,
           "compared_fields": list(FIELDS), "differences": diffs, "metrics": metric_rows}
    with open(out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    print("%-28s %6s %6s %6s %9s  %s" % ("run", "eps", "rerun", "same", "success", "(published -> rerun)"))
    for r in runs:
        print("%-28s %6d %6d %6d %4d->%-4d" % (r["run"], r["episodes"], r["rerun"], r["identical"],
                                              r["success_published"], r["success_rerun"]))
    print("-" * 72)
    print("episodes %d | rerun %d | missing %d | identical %d | same success/fail %d"
          % (tot["episodes"], tot["rerun"], tot["missing"], tot["identical"], tot["success_same"]))
    print("rerun device(s):")
    for k, v in devices.items():
        print("  %s  (%d episodes)" % (k, v))
    bad = [m for m in metric_rows if not m["same"]]
    print("headline metrics: %d compared, %d differ" % (len(metric_rows), len(bad)))
    for m in bad[:40]:
        print("  %-22s %-14s %s -> %s" % (m["group"], m["metric"], m["published"], m["rerun"]))
    print("saved %s" % out)
    return 2 if tot["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
