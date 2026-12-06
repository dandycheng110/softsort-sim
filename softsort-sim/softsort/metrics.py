# -*- coding: utf-8 -*-
"""Metrics from episode records.  Standard library only (the validator re-runs this on a laptop).

Definitions (per set x policy x gate; paired metrics match the same episode ids):
  grasp_sr        first grasp attempt lifted the object >= 3 cm (scored from the simulator)
  success         object ended in its correct container (cup / food box / non-food box)
  raw_success     success rate of the UNGATED pipeline
  coverage        share of episodes the gate let through (final decision PASS)
  trustworthy     success rate among the episodes the gate let through
  mis_sort        object ended in the wrong box (task B)
  contamination   a non-food object ended in the FOOD box (task B)
  abstain_recall  of the episodes the ungated pipeline failed, share the gated pipeline abstained on
  rescue_rate     of the episodes the ungated pipeline failed, share the gated pipeline still got right
  false_abstain   of the episodes the ungated pipeline got right, share the gated pipeline abstained on
"""
import math
from collections import defaultdict


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def _key(r):
    return (r["set"], r["policy"], r["gate"])


def group_metrics(rs):
    n = len(rs)
    att = [r for r in rs if r["n_attempts"] > 0]
    out = {
        "n": n,
        "grasp_sr": rate(sum(1 for r in att if r["first_lift_gt"]), len(att)),
        "success": rate(sum(1 for r in rs if r["success"]), n),
        "coverage": rate(sum(1 for r in rs if r["decision"] == "PASS"), n),
        "abstain": rate(sum(1 for r in rs if r["decision"] == "ABSTAIN"), n),
        "trustworthy": rate(sum(1 for r in rs if r["decision"] == "PASS" and r["success"]),
                            sum(1 for r in rs if r["decision"] == "PASS")),
        "mis_sort": rate(sum(1 for r in rs if r["wrong_box"]), n),
        "contamination": rate(sum(1 for r in rs if r["contamination"]), n),
        "regrasp_episodes": sum(1 for r in rs if r["n_blocks"] > 0),
    }
    reasons = defaultdict(int)
    for r in rs:
        if r["decision"] != "PASS":
            for x in r["reasons"]:
                reasons[x] += 1
    out["abstain_reasons"] = dict(sorted(reasons.items()))
    return out


def paired(on, off):
    """on/off: dicts episode_id -> record for the same set & policy."""
    ids = sorted(set(on) & set(off))
    fail = [i for i in ids if not off[i]["success"]]
    ok = [i for i in ids if off[i]["success"]]
    return {
        "n_pairs": len(ids),
        "abstain_recall": rate(sum(1 for i in fail if on[i]["decision"] == "ABSTAIN"), len(fail)),
        "rescue_rate": rate(sum(1 for i in fail if on[i]["success"]), len(fail)),
        "false_abstain": rate(sum(1 for i in ok if on[i]["decision"] == "ABSTAIN"), len(ok)),
        "harm_after_pass": rate(sum(1 for i in ids if on[i]["decision"] == "PASS" and not on[i]["success"]), len(ids)),
    }


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[_key(r)].append(r)
    out = {"groups": {}, "paired": {}, "by_task": {}, "generalization": {}}
    for k in sorted(groups):
        out["groups"]["|".join(k)] = group_metrics(groups[k])
        for task in ("A", "B"):
            sub = [r for r in groups[k] if r["task"] == task]
            if sub:
                out["by_task"]["|".join(k + (task,))] = group_metrics(sub)
    for (st, pol, g) in sorted(groups):
        base = pol[:-2] if pol.endswith("11") else pol
        if g != "on" or (st, base, "off") not in groups:
            continue
        on = {r["episode_id"]: r for r in groups[(st, pol, "on")]}
        off = {r["episode_id"]: r for r in groups[(st, base, "off")]}
        out["paired"]["%s|%s" % (st, pol)] = paired(on, off)
        for task in ("A", "B"):
            on_t = {i: r for i, r in on.items() if r["task"] == task}
            off_t = {i: r for i, r in off.items() if r["task"] == task}
            if on_t:
                out["paired"]["%s|%s|%s" % (st, pol, task)] = paired(on_t, off_t)
    for pol in ("act", "rule", "oracle"):
        for task in ("A", "B"):
            base = out["by_task"].get("nominal|%s|off|%s" % (pol, task))
            if not base:
                continue
            for st in ("cloth", "shift"):
                cur = out["by_task"].get("%s|%s|off|%s" % (st, pol, task))
                if cur and base["success"]["rate"] is not None and cur["success"]["rate"] is not None:
                    out["generalization"]["%s|%s|%s" % (st, pol, task)] = round(
                        100 * (base["success"]["rate"] - cur["success"]["rate"]), 1)
    return out


def sector_map(records):
    """Success per (object, r, deg) cell for the sector sweep."""
    cells = defaultdict(lambda: [0, 0])
    for r in records:
        if r["set"] != "sector":
            continue
        k = "%s|%s|%.3f|%.1f" % (r["policy"], r["obj"], r["r"], r["deg"])
        cells[k][1] += 1
        cells[k][0] += 1 if r["success"] else 0
    return {k: v for k, v in sorted(cells.items())}
