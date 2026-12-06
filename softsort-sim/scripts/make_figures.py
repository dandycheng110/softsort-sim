# -*- coding: utf-8 -*-
"""Figures for the report (matplotlib).  Reads the published results folder + engineering logs.

  python3 scripts/make_figures.py RESULTS_DIR ENG_DIR OUT_DIR
"""
import glob
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from softsort import catalog  # noqa: E402

C = {"ink": "#1f2933", "muted": "#7b8794", "grid": "#e4e7eb", "a": "#2f6fdf", "b": "#e0782f", "c": "#2f9e6f",
     "d": "#8e5cd9", "bad": "#d64545"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink"], "xtick.color": C["ink"],
                     "ytick.color": C["ink"], "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def sector(res, out):
    m = json.load(open(os.path.join(res, "metrics.json")))["sector_map"]
    R, D = list(catalog.FAN_SWEEP_R), list(catalog.FAN_SWEEP_DEG)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), subplot_kw={"projection": "polar"})
    for ax, pol, title in zip(axes, ("oracle", "act"), ("Scripted planner (ground-truth pose)", "ACT policy (trained on ROCm)")):
        grid = np.zeros((len(R), len(D)))
        cnt = np.zeros_like(grid)
        for k, (s, n) in m.items():
            p, obj, r, d = k.split("|")
            if p != pol:
                continue
            i, j = R.index(min(R, key=lambda x: abs(x - float(r)))), D.index(min(D, key=lambda x: abs(x - float(d))))
            grid[i, j] += s
            cnt[i, j] += n
        frac = grid / np.maximum(cnt, 1)
        th = np.radians(np.array(D))
        dth = np.radians(D[1] - D[0])
        dr = R[1] - R[0]
        for i, r in enumerate(R):
            for j, t in enumerate(th):
                ax.bar(t, dr, width=dth, bottom=r - dr / 2, color=plt.cm.RdYlGn(frac[i, j]), edgecolor="white", linewidth=0.8)
                ax.text(t, r, "%d/%d" % (grid[i, j], cnt[i, j]), ha="center", va="center", fontsize=6.5, color=C["ink"])
        ax.set_thetamin(D[0] - 8)
        ax.set_thetamax(D[-1] + 8)
        ax.set_rorigin(0)
        ax.set_ylim(0.0, R[-1] + dr)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(1)
        ax.set_yticks(R)
        ax.set_yticklabels(["%.0f" % (100 * r) for r in R], fontsize=7)
        ax.set_title("%s\n%d / %d grasps placed in the cup" % (title, int(grid.sum()), int(cnt.sum())), fontsize=10)
    fig.text(0.5, 0.02, "radius from the shoulder-pan axis (cm), angle = azimuth (left of the arm is +); each cell = 6 rigid objects",
             ha="center", fontsize=8, color=C["muted"])
    fig.savefig(os.path.join(out, "fig_sector_map.png"), bbox_inches="tight")
    plt.close(fig)


def ablation(eng, out):
    t = json.load(open(os.path.join(eng, "soft_ablation_table.json")))
    names = list(t.keys())
    labels = ["first version", "+ grip pads", "+ gentle squeeze\n(30% -> 20%)", "+ bigger boxes", "+ object-centred drop,\nslow carry, wide release"]
    objs = list(t[names[0]]["per_obj"].keys())
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(names))
    tot = [t[n]["success"] / t[n]["n"] for n in names]
    ax.bar(x, tot, color=C["a"], width=0.55)
    for i, n in enumerate(names):
        ax.text(i, tot[i] + 0.015, "%d/%d" % (t[n]["success"], t[n]["n"]), ha="center", fontsize=9)
    for o, mk in zip(objs, ("o", "s", "^", "D", "v", "P")):
        ys = [int(t[n]["per_obj"][o].split("/")[0]) / int(t[n]["per_obj"][o].split("/")[1].split()[0]) for n in names]
        ax.plot(x, ys, marker=mk, linewidth=1, label=o.replace("_", " "), alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels[:len(names)], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("placed in the correct box")
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="lower right")
    ax.grid(axis="y", color=C["grid"])
    ax.set_title("Soft objects: each fix on the same 48 episodes (6 objects x 8 poses, scripted planner)", fontsize=10)
    fig.savefig(os.path.join(out, "fig_soft_ablation.png"), bbox_inches="tight")
    plt.close(fig)


def two_numbers(res, out):
    s = json.load(open(os.path.join(res, "metrics.json")))["summary"]["by_task"]
    sets = ["nominal", "cloth", "shift", "unseen"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, task, title in zip(axes, ("A", "B"), ("Task A: rigid parts -> cup", "Task B: soft objects -> food / non-food")):
        x = np.arange(len(sets))
        w = 0.2
        for k, (pol, col) in enumerate((("act", C["a"]), ("rule", C["c"]))):
            raw = [s.get("%s|%s|off|%s" % (st, pol, task), {}).get("success", {}).get("rate") or 0 for st in sets]
            tru = [s.get("%s|%s|on|%s" % (st, pol, task), {}).get("trustworthy", {}).get("rate") or 0 for st in sets]
            cov = [s.get("%s|%s|on|%s" % (st, pol, task), {}).get("coverage", {}).get("rate") or 0 for st in sets]
            ax.bar(x + (2 * k - 1.5) * w, raw, w, color=col, alpha=0.45, label="%s raw" % pol.upper())
            ax.bar(x + (2 * k - 0.5) * w, tru, w, color=col, label="%s trustworthy" % pol.upper())
            for i in range(len(sets)):
                ax.text(x[i] + (2 * k - 0.5) * w, tru[i] + 0.02, "%d%%" % round(100 * cov[i]), ha="center", fontsize=6.5, color=C["muted"])
        ax.set_xticks(x)
        ax.set_xticklabels(["nominal", "table cloth", "displaced", "unseen object"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", color=C["grid"])
    axes[0].set_ylabel("success rate")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, -0.11, "pale = raw success (ungated); solid = success among episodes the gate let through; grey % = coverage (share let through)",
             ha="center", fontsize=8, color=C["muted"])
    fig.savefig(os.path.join(out, "fig_raw_vs_trustworthy.png"), bbox_inches="tight")
    plt.close(fig)


def perception_fig(eng, out):
    d = json.load(open(os.path.join(eng, "exemplar_eval.json")))["summary"]
    c = json.load(open(os.path.join(eng, "classifier_eval.json")))["accuracy"]

    def frac(s_):
        a, b = s_.split("/")
        return int(a), int(b)

    cnn = {}
    for tab in ("wood", "cloth"):
        a1, b1 = frac(c["rigid_%s" % tab])
        a2, b2 = frac(c["soft_%s" % tab])
        cnn[tab] = "%d/%d" % (a1 + a2, b1 + b2)
    modes = [("text", "OWLv2 zero-shot\ntext prompts"), ("exemplar", "OWLv2 + 4 photos\n(class head)"),
             ("region", "OWLv2 features,\nnearest photo"), ("cnn", "small CNN trained\non ROCm (2 min)")]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    x = np.arange(len(modes))
    for k, (tab, col) in enumerate((("wood", C["a"]), ("cloth", C["b"]))):
        v = []
        for m, _ in modes:
            a, b = frac(cnn[tab] if m == "cnn" else d.get("%s_%s" % (m, tab), "0/1"))
            v.append(a / b)
        ax.bar(x + (k - 0.5) * 0.35, v, 0.35, color=col, label="%s table%s" % (tab, " (never in CNN training)" if tab == "cloth" else ""))
        for i in range(len(v)):
            ax.text(x[i] + (k - 0.5) * 0.35, v[i] + 0.02, "%d%%" % round(100 * v[i]), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in modes], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("object named correctly")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", color=C["grid"])
    ax.set_title("Naming the object on the simulated top camera (12 object models, held-out photos)", fontsize=10)
    fig.savefig(os.path.join(out, "fig_perception.png"), bbox_inches="tight")
    plt.close(fig)


def training(eng, out):
    fig, ax = plt.subplots(figsize=(7, 3))
    for task, col in (("A", C["a"]), ("B", C["b"])):
        p = os.path.join(eng, "train_%sqt.log" % task)
        if not os.path.exists(p):
            continue
        L = open(p).read()
        pts = []
        for st, lo in re.findall(r"step:(\S+) .*?loss:(\S+)", L):
            v = float(st[:-1]) * 1000 if st.endswith("K") else float(st)
            pts.append((v, float(lo)))
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=col, label="task %s" % task)
    ax.set_yscale("log")
    ax.set_xlabel("training step (batch 64)")
    ax.set_ylabel("ACT loss")
    ax.legend(frameon=False)
    ax.grid(color=C["grid"])
    ax.set_title("ACT training on AMD Radeon 8060S (ROCm)", fontsize=10)
    fig.savefig(os.path.join(out, "fig_training.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    res, eng, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    for fn, args in ((sector, (res, out)), (ablation, (eng, out)), (two_numbers, (res, out)), (perception_fig, (eng, out)),
                     (training, (eng, out))):
        try:
            fn(*args)
            print("ok", fn.__name__)
        except Exception as e:
            print("FAIL", fn.__name__, type(e).__name__, e)


if __name__ == "__main__":
    main()
