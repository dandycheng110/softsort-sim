# -*- coding: utf-8 -*-
"""Pick representative episodes from the results for the demo videos (prints EPISODE:POLICY:GATE items)."""
import glob, json, os, sys


def load(res, st, pol, g):
    d = os.path.join(res, "episodes", st, "%s_gate-%s" % (pol, g))
    return {json.load(open(p))["episode_id"]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(glob.escape(d), "*.json")))}


def main():
    res = sys.argv[1]
    picks = []
    on = load(res, "nominal", "act", "on")
    off = load(res, "nominal", "act", "off")

    def first(cond, src=on):
        for i, r in src.items():
            if cond(r):
                return i
        return None
    want = [
        ("A screw into the cup", lambda r: r["task"] == "A" and r["obj"] == "screw_m6x10" and r["success"] and r["n_blocks"] == 0),
        ("B tea bag into the food box", lambda r: r["task"] == "B" and r["obj"] == "tea_bag" and r["success"]),
        ("B sponge into the non-food box", lambda r: r["task"] == "B" and r["obj"] == "sponge" and r["success"]),
        ("gate blocked then re-grasped", lambda r: r["n_blocks"] > 0 and r["success"]),
        ("gate abstained to the to-confirm tray", lambda r: r["decision"] == "ABSTAIN" and r["route"] == "confirm"),
    ]
    for name, c in want:
        i = first(c)
        if i:
            picks.append("%s:act:on" % i)
            if i in off and not off[i]["success"]:
                picks.append("%s:act:off" % i)
    un = load(res, "unseen", "act", "on")
    for o in ("bolt_m8x30",):
        for i, r in un.items():
            if r["obj"] == o and r["success"]:
                picks.append("%s:act:on" % i)
                break
    cl = load(res, "cloth", "act", "on")
    for i, r in cl.items():
        if r["task"] == "B" and r["success"]:
            picks.append("%s:act:on" % i)
            break
    ru = load(res, "unseen", "rule", "on")
    for i, r in ru.items():
        if r["obj"] == "marshmallow" and r["success"]:
            picks.append("%s:rule:on" % i)
            break
    seen, out = set(), []
    for p in picks:
        if p not in seen:
            seen.add(p)
            out.append(p)
    print(" ".join(out[:11]))


if __name__ == "__main__":
    main()
