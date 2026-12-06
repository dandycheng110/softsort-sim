# -*- coding: utf-8 -*-
"""Fill the report template with tables computed from the published results (no hand-copied numbers).

  python3 scripts/make_report.py TEMPLATE.md RESULTS_DIR ENG_DIR OUT.md
Every {{NAME}} in the template is replaced by the table or number of the same name below.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def pct(m, key="rate"):
    if not m or m.get(key) is None:
        return "–"
    return "%d%%" % round(100 * m[key])


def frac(m):
    if not m or m.get("n") in (None, 0):
        return "–"
    return "%d/%d" % (m["k"], m["n"])


def pf(m):
    if not m or not m.get("n"):
        return "–"
    lo, hi = m["ci95"]
    return "%s（%d/%d；95%% CI %d–%d%%）" % (pct(m), m["k"], m["n"], round(100 * lo), round(100 * hi))


def short(m):
    if not m or not m.get("n"):
        return "–"
    return "%s %s" % (pct(m), "(%d/%d)" % (m["k"], m["n"]))


POL = {"act": "ACT", "rule": "規則式", "oracle": "示範員（真值）", "act11": "ACT（閘門 v1.1）", "rule11": "規則式（閘門 v1.1）"}
SET = {"nominal": "正常", "cloth": "換桌布", "shift": "位移", "unseen": "沒看過的物件"}


def table_main(S, task):
    rows = ["| 策略 | 閘門 | 回合 | 抓取成功率 | 成功率 | 放行率 | 可信成功率 | 分錯盒 | 汙染食品盒 | 重抓過 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for pol, g in (("act", "off"), ("act", "on"), ("act11", "on"), ("rule", "off"), ("rule", "on"), ("rule11", "on"),
                   ("oracle", "off")):
        m = S["by_task"].get("nominal|%s|%s|%s" % (pol, g, task))
        if not m:
            continue
        rows.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %d |" % (
            POL[pol], "開" if g == "on" else "關", m["n"], short(m["grasp_sr"]), short(m["success"]),
            short(m["coverage"]) if g == "on" else "–", short(m["trustworthy"]) if g == "on" else "–",
            short(m["mis_sort"]) if task == "B" else "–", short(m["contamination"]) if task == "B" else "–",
            m["regrasp_episodes"]))
    return "\n".join(rows)


def table_gen(S):
    rows = ["| 任務 | 策略 | 條件 | 原始成功率（閘門關） | 放行率（閘門開） | 可信成功率（閘門開） | 比正常掉幾個百分點 |",
            "|---|---|---|---|---|---|---|"]
    for task in ("A", "B"):
        for pol in ("act", "act11", "rule", "rule11"):
            base = pol[:-2] if pol.endswith("11") else pol
            for st in ("nominal", "cloth", "shift", "unseen"):
                off = S["by_task"].get("%s|%s|off|%s" % (st, base, task))
                on = S["by_task"].get("%s|%s|on|%s" % (st, pol, task))
                if not off or (pol != base and not on):
                    continue
                drop = S["generalization"].get("%s|%s|%s" % (st, base, task))
                rows.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    task, POL[pol], SET[st], short(off["success"]), short(on["coverage"]) if on else "–",
                    short(on["trustworthy"]) if on else "–", "%.0f" % drop if drop is not None else "–"))
    return "\n".join(rows)


def table_paired(S):
    rows = ["| 任務 | 策略 | 條件 | 沒閘門會失敗的回合 | 閘門擋下（拒答率） | 閘門救回（重抓成功） | 誤拒（本來會成功卻擋下） | 放行後仍失敗 |",
            "|---|---|---|---|---|---|---|---|"]
    for task in ("A", "B"):
        for pol in ("act", "act11", "rule", "rule11"):
            for st in ("nominal", "cloth", "shift", "unseen"):
                p = S["paired"].get("%s|%s|%s" % (st, pol, task))
                if not p:
                    continue
                rows.append("| %s | %s | %s | %d | %s | %s | %s | %s |" % (
                    task, POL[pol], SET[st], p["abstain_recall"]["n"], short(p["abstain_recall"]), short(p["rescue_rate"]),
                    short(p["false_abstain"]), short(p["harm_after_pass"])))
    return "\n".join(rows)


def _load_eps(res, st, pol, g):
    d = os.path.join(res, "episodes", st, "%s_gate-%s" % (pol, g))
    out = {}
    if os.path.isdir(d):
        for f in os.listdir(d):
            r = json.load(open(os.path.join(d, f)))
            out[r["episode_id"]] = r
    return out


def sort_acc(recs_dir, pol, g, sets=("nominal",)):
    """Placed into food/non-food boxes: share placed into the right one (task B)."""
    k = n = 0
    for st in sets:
        d = os.path.join(recs_dir, "episodes", st, "%s_gate-%s" % (pol, g))
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            r = json.load(open(os.path.join(d, f)))
            if r["task"] == "B" and r["where"] in ("food", "nonfood"):
                n += 1
                k += 1 if r["where"] == r["target"] else 0
    return {"k": k, "n": n, "rate": (k / n) if n else None}


def table_targets(S, res):
    def g(key):
        return S["by_task"].get(key) or {}

    act_on_B = g("nominal|act|on|B")
    act_off_A, act_off_B = g("nominal|act|off|A"), g("nominal|act|off|B")
    pA, pB = S["paired"].get("nominal|act|A", {}), S["paired"].get("nominal|act|B", {})
    sa_off, sa_on = sort_acc(res, "act", "off"), sort_acc(res, "act", "on")
    drops = [S["generalization"].get(k) for k in ("cloth|act|A", "cloth|act|B", "shift|act|A", "shift|act|B")]
    drops = [d for d in drops if d is not None]
    rows = ["| 提案指標 | 門檻 | 目標 | 實測（ACT，正常條件） | 判定 |", "|---|---|---|---|---|"]

    def judge(v, thr, tgt, higher=True):
        if v is None:
            return "–"
        if higher:
            return "達標" if v >= tgt else ("過門檻" if v >= thr else "未過")
        return "達標" if v <= tgt else ("過門檻" if v <= thr else "未過")

    def r_(m):
        return None if not m or m.get("rate") is None else m["rate"]

    gsr = [m for m in (act_off_A.get("grasp_sr"), act_off_B.get("grasp_sr")) if m and m.get("n")]
    gsr_k, gsr_n = sum(m["k"] for m in gsr), sum(m["n"] for m in gsr)
    v = gsr_k / gsr_n if gsr_n else None
    rows.append("| 抓取成功率 | ≥ 70%%（n ≥ 30） | ≥ 85%% | %s（%d/%d，兩任務合計） | %s |" % (
        "–" if v is None else "%d%%" % round(100 * v), gsr_k, gsr_n, judge(v, 0.70, 0.85)))
    rows.append("| 分類正確率（放進食品／非食品盒者） | ≥ 85%% | ≥ 95%% | 閘門關 %s；閘門開 %s | %s |" % (
        "–" if sa_off["rate"] is None else "%d%%（%d/%d）" % (round(100 * sa_off["rate"]), sa_off["k"], sa_off["n"]),
        "–" if sa_on["rate"] is None else "%d%%（%d/%d）" % (round(100 * sa_on["rate"]), sa_on["k"], sa_on["n"]),
        judge(sa_on["rate"], 0.85, 0.95)))
    ms = r_(act_on_B.get("mis_sort"))
    rows.append("| 分錯率 | ≤ 15%% | ≤ 5%% | 閘門關 %s；閘門開 %s | %s |" % (
        short(act_off_B.get("mis_sort")), short(act_on_B.get("mis_sort")), judge(ms, 0.15, 0.05, higher=False)))
    # counted per episode: a would-fail episode is "caught" if the gated run abstained OR still succeeded
    on, off = _load_eps(res, "nominal", "act", "on"), _load_eps(res, "nominal", "act", "off")
    fail = [i for i in off if not off[i]["success"] and i in on]
    ab = [i for i in fail if on[i]["decision"] == "ABSTAIN"]
    ok_ = [i for i in fail if on[i]["success"]]
    caught = [i for i in fail if on[i]["decision"] == "ABSTAIN" or on[i]["success"]]
    v = len(caught) / len(fail) if fail else None
    rows.append("| 拒答率（會失敗的回合被擋下或救回） | ≥ 70%% | ≥ 90%% | %s（%d 個會失敗的回合：擋下 %d、重抓救回 %d，重疊 %d） | %s |" % (
        "–" if v is None else "%d%%" % round(100 * v), len(fail), len(ab), len(ok_), len(ab) + len(ok_) - len(caught),
        judge(v, 0.70, 0.90)))
    fa = [m for m in (pA.get("false_abstain"), pB.get("false_abstain")) if m and m.get("n")]
    fk, fn = sum(m["k"] for m in fa), sum(m["n"] for m in fa)
    v = fk / fn if fn else None
    rows.append("| 誤拒率 | ≤ 20%% | ≤ 10%% | %s（%d/%d） | %s |" % ("–" if v is None else "%d%%" % round(100 * v), fk, fn,
                                                               judge(v, 0.20, 0.10, higher=False)))
    v = max(drops) / 100.0 if drops else None
    rows.append("| 泛化（換桌布／位移）最大下降 | ≤ 20 個百分點 | ≤ 10 個百分點 | %s | %s |" % (
        "–" if v is None else "%.0f 個百分點（四項：%s）" % (100 * v, "、".join("%.0f" % d for d in drops)),
        judge(v, 0.20, 0.10, higher=False)))
    return "\n".join(rows)


def table_soft(eng):
    t = json.load(open(os.path.join(eng, "soft_ablation_table.json")))
    names = {"S1_first_version": "初版", "S2_+grip_pads": "+ 指尖墊片", "S3_+gentle_squeeze20": "+ 輕擠（30% → 20%）",
             "S4_+bigger_boxes": "+ 盒子加大", "S5_+object_centred_drop_slow_carry_wide_release": "+ 物件中心對準、慢搬、放開張大"}
    objs = list(next(iter(t.values()))["per_obj"].keys())
    head = "| 設定 | 合計 | 放開後卡住 | " + " | ".join(o.replace("_", " ") for o in objs) + " |"
    rows = [head, "|" + "---|" * (3 + len(objs))]
    for k, v in t.items():
        rows.append("| %s | %d/%d | %d | %s |" % (names.get(k, k), v["success"], v["n"], v["stuck"],
                                                 " | ".join(v["per_obj"][o].split()[0] for o in objs)))
    return "\n".join(rows)


def table_rigid(eng):
    recs = json.load(open(os.path.join(eng, "rigid_final.json")))
    objs = []
    for r in recs:
        if r["obj"] not in objs:
            objs.append(r["obj"])
    rows = ["| 物件 | 放進杯子 | 備註 |", "|---|---|---|"]
    note = {"bolt_m8x30": "訓練沒看過的物件模型", "screw_m6x10": "夾螺絲頭（10 mm）", "bottle_cap": "輕、寬扁，用 1.2 N·m 夾"}
    tot = 0
    for o in objs:
        rr = [r for r in recs if r["obj"] == o]
        k = sum(1 for r in rr if r.get("success"))
        tot += k
        rows.append("| %s | %d/%d | %s |" % (o.replace("_", " "), k, len(rr), note.get(o, "")))
    rows.append("| 合計 | %d/%d | |" % (tot, len(recs)))
    return "\n".join(rows)


def table_perc(eng):
    d = json.load(open(os.path.join(eng, "exemplar_eval.json")))["summary"]
    c = json.load(open(os.path.join(eng, "classifier_eval.json")))
    acc = c["accuracy"]
    secs = c["seconds_train_gpu"]
    if not c.get("epochs"):
        # eval-only re-run after the mask fix; the weights (and their training time) come from the first run
        first = os.path.join(eng, "run1", "classifier_eval_v1mask.json")
        if os.path.exists(first):
            secs = json.load(open(first))["seconds_train_gpu"]

    def add(a, b):
        x1, y1 = map(int, a.split("/"))
        x2, y2 = map(int, b.split("/"))
        return "%d/%d" % (x1 + x2, y1 + y2)

    rows = ["| 方法 | 木桌（訓練時有） | 紅白格子桌布（訓練時沒有） |", "|---|---|---|",
            "| OWLv2 零樣本文字提示 | %s | %s |" % (d["text_wood"], d["text_cloth"]),
            "| OWLv2 + 每類 4 張登記照（分類頭） | %s | %s |" % (d["exemplar_wood"], d["exemplar_cloth"]),
            "| OWLv2 特徵 + 最近的登記照 | %s | %s |" % (d["region_wood"], d["region_cloth"]),
            "| 小型 CNN（ROCm 訓練 %.0f 秒） | %s | %s |" % (secs, add(acc["rigid_wood"], acc["soft_wood"]),
                                                     add(acc["rigid_cloth"], acc["soft_cloth"]))]
    return "\n".join(rows)


def table_reasons(S):
    rows = ["| 任務 | 條件 | 閘門版本 | 不放行原因（次數；一回合可有多個原因） |", "|---|---|---|---|"]
    for task in ("A", "B"):
        for st in ("nominal", "cloth", "shift", "unseen"):
            for pol, ver in (("act", "v1.0"), ("act11", "v1.1")):
                m = S["by_task"].get("%s|%s|on|%s" % (st, pol, task))
                if not m:
                    continue
                rs = ", ".join("%s %d" % (k, v) for k, v in sorted(m["abstain_reasons"].items(), key=lambda kv: -kv[1]))
                rows.append("| %s | %s | %s | %s |" % (task, SET[st], ver, rs or "–"))
    return "\n".join(rows)


def main():
    tpl, res, eng, outp = sys.argv[1:5]
    M = json.load(open(os.path.join(res, "metrics.json")))
    S = M["summary"]
    env = json.load(open(os.path.join(res, "ENV.json"))) if os.path.exists(os.path.join(res, "ENV.json")) else {}
    vals = {
        "TABLE_MAIN_A": table_main(S, "A"), "TABLE_MAIN_B": table_main(S, "B"), "TABLE_GEN": table_gen(S),
        "TABLE_PAIRED": table_paired(S), "TABLE_TARGETS": table_targets(S, res), "TABLE_SOFT": table_soft(eng),
        "TABLE_RIGID": table_rigid(eng), "TABLE_PERC": table_perc(eng), "TABLE_REASONS": table_reasons(S),
        "N_RECORDS": str(M.get("n_records", "")),
        "MANIFEST_SHA": open(os.path.join(res, "MANIFEST.sha256")).read().split()[0],
        "GATE_SHA": json.load(open(os.path.join(res, "gate.json")))["thresholds_sha256"],
        "GATE_JSON": json.dumps(json.load(open(os.path.join(res, "gate.json")))["thresholds"], indent=1, sort_keys=True),
        "ENV_JSON": json.dumps(env, indent=1, sort_keys=True, ensure_ascii=False),
    }
    t = open(tpl, encoding="utf-8").read()
    missing = sorted(set(re.findall(r"{{(\w+)}}", t)) - set(vals))
    for k, v in vals.items():
        t = t.replace("{{%s}}" % k, v)
    open(outp, "w", encoding="utf-8").write(t)
    print("written", outp, "missing:", missing)


if __name__ == "__main__":
    main()
