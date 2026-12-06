"""Build 看模擬.ipynb (nbformat 4) for the AUP cloud.

  python3 build_notebook.py OUT.ipynb
"""
import json
import sys

MD_INTRO = """# 看模擬：在 AMD ROCm 雲端即時看 SoftSort-Sim

**怎麼用**

1. 上面選單按 **Run → Run All Cells**，第一次大約 30 秒（要把模型載到 GPU）。
2. 拉到最下面，從「要看哪段」選一段，或選「自己輸入回合編號」再填編號；也可以改策略、開關閘門、調速度。
3. 按 **開始**：畫面會一邊跑一邊更新（前方鏡頭，右上角小圖是俯視鏡頭），旁邊列出閘門每一次的判斷。速度預設「即時」，模擬 1 秒就播 1 秒。
4. 跑完會存成影片、可以重播，並自動跟正式考試的紀錄對帳。

**說明**

- 這是「重跑」：同一個回合、同樣的模型和門檻，結果應該跟正式考試一模一樣。
- 模型（ACT、辨識 CNN）在 ROCm 的 GPU 上算；MuJoCo 的物理在同一台主機的 CPU 上算。
- 影片存在 `softsort_yd/看模擬_影片/`。
- 伺服器有時間限制（開伺服器時設定的分鐘數），時間到會自動關；左下角的 Runtime 是剩下的時間。
"""

CODE_LOAD = r'''# 1. 載入程式、模型與考卷（約 30 秒）
import os, sys, io, json, time
os.environ.setdefault("MUJOCO_GL", "egl")
W = os.path.expanduser("~/softsort_yd")
R = os.path.join(W, "softsort-sim")
if R not in sys.path:
    sys.path.insert(0, R)

import numpy as np
import torch
from PIL import Image

from softsort import gate, perception
from softsort import env as env_mod
from softsort.policy_act import ActRunner
from softsort.runner import Runner

proto = json.load(open(os.path.join(R, "configs", "protocol.json")))
EPS = {e["id"]: e for st in proto["sets"].values() for e in st}
CFG = json.load(open(os.path.join(R, "configs", "gate.json")))["thresholds"]
CLF = perception.CropClassifier(os.path.join(W, "perception", "cropnet.pt"), "cuda")
ACTS = {"A": ActRunner(os.path.join(W, "train", "act_Aqt", "checkpoints", "last", "pretrained_model"), "cuda"),
        "B": ActRunner(os.path.join(W, "train", "act_Bqt", "checkpoints", "last", "pretrained_model"), "cuda")}
RUNNER = Runner(acts=ACTS, gate_cfg=CFG, perc_mode="cnn", clf=CLF)

print("GPU：", torch.cuda.get_device_name(0), "｜ROCm（HIP）", torch.version.hip)
print("閘門門檻 SHA-256：", gate.cfg_sha256(CFG)[:16], "…（報告寫的是 baee39438af39e87…）")
print("考卷一共", len(EPS), "個回合：")
for s, lst in proto["sets"].items():
    ids = [e["id"] for e in lst]
    print(f"  {s:<8}{len(ids):>4} 個，編號從 {ids[0]} 到 {ids[-1]}")
'''

CODE_TOOLS = r'''# 2. 看模擬用的小工具（不用改）
import ipywidgets as wd
import imageio.v3 as iio
from IPython.display import display

STAGE = {"pre_grasp": "出手前", "post_grasp": "夾緊後", "in_transit": "搬運中", "after_block": "鬆開之後"}
DECISION = {"PASS": "放行", "ABSTAIN": "不硬做", "BLOCK": "鬆開重抓", "RETRY": "再抓一次"}
REASON = {"OK": "沒問題", "UNGATED": "閘門關著，照做", "ORACLE": "示範員用真值位置",
          "LOW_CONFIDENCE": "辨識信心不夠", "AMBIGUOUS_CLASS": "前兩名太接近", "FOOD_UNSURE": "不確定是食品",
          "NONFOOD_UNSURE": "不確定是非食品", "OUTSIDE_VERIFIED_FAN": "在驗證過的扇形區外",
          "SIZE_MISMATCH": "尺寸對不上", "NO_DETECTION": "沒看到物件", "JAW_CLOSED_ON_NOTHING": "夾爪夾空了",
          "NO_GRIP_FORCE": "沒感覺到握力", "SLIPPED": "東西滑掉了", "REGRASP_LIMIT": "重抓次數用完"}
WHERE = {"cup": "杯子", "food": "食品盒", "nonfood": "非食品盒", "confirm": "待確認盤", "table": "桌上",
         "held": "還在夾爪上"}
POLICY = {"act": "ACT（ROCm 上訓練的模型）", "rule": "規則式", "oracle": "示範員（真值位置）"}
OBJ = {"screw_m6x10": "M6 螺絲", "hex_nut_m10": "M10 螺帽", "wood_cube": "木塊", "aa_battery": "AA 電池",
       "bottle_cap": "瓶蓋", "bolt_m8x30": "M8 螺栓（沒看過）", "sponge": "海綿", "tea_bag": "立體茶包",
       "pom_pom": "毛球", "paper_ball": "紙團", "marshmallow": "棉花糖（沒看過）", "dish_cloth": "抹布（沒看過）"}


def reason_text(rs):
    out = []
    for r in rs or []:
        if r.startswith("PLAN_"):
            out.append("規劃不出路徑")
        elif r.startswith("REGRASP_") and r[8:].isdigit():
            out.append("第 %s 次重抓" % r[8:])
        else:
            out.append(REASON.get(r, r))
    return "、".join(out)


# ---- 閘門每判斷一次就記下來（只是旁聽，不改任何判斷）----
LIVE = {"log": [], "t": 0, "gate_on": True, "speed": 1.0, "t0": 0.0}
if not hasattr(gate, "_viewer_orig"):
    gate._viewer_orig = {"pre_grasp": gate.pre_grasp, "after_block": gate.after_block,
                         "STAGES": dict(gate.STAGES)}


def _listen(stage, fn):
    def wrapped(*a, **k):
        res = fn(*a, **k)
        LIVE["log"].append((LIVE["t"], stage, res.get("decision"), list(res.get("reasons") or [])))
        _show_log()
        return res
    return wrapped


gate.pre_grasp = _listen("pre_grasp", gate._viewer_orig["pre_grasp"])
gate.after_block = _listen("after_block", gate._viewer_orig["after_block"])
for _k, _fn in gate._viewer_orig["STAGES"].items():
    gate.STAGES[_k] = _listen(_k, _fn)

# ---- 每走一步拍一張（前方鏡頭＋右上角俯視），每 2 步送一張到畫面 ----
if not hasattr(env_mod.Env, "_viewer_orig_step"):
    env_mod.Env._viewer_orig_step = env_mod.Env.step
FRAMES = []
SHOW_EVERY = 2


def _compose(e):
    front = e.render("front", 640, 480)
    top = e.render("top", 480, 480)[60:420, 60:420]
    inset = top[::2, ::2]
    f = front.copy()
    f[8:8 + inset.shape[0], 640 - 8 - inset.shape[1]:640 - 8] = inset
    return f


def _jpeg(arr, q=80):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG", quality=q)
    return b.getvalue()


def _step(self_env, a):
    env_mod.Env._viewer_orig_step(self_env, a)
    LIVE["t"] += 1
    f = _compose(self_env)
    FRAMES.append(f)
    if LIVE["speed"] > 0:                      # 照真實時間播：模擬 1 秒就等 1 秒（2 倍速就等一半）
        wait = LIVE["t0"] + LIVE["t"] / 20 / LIVE["speed"] - time.time()
        if wait > 0:
            time.sleep(wait)
    if LIVE["t"] % SHOW_EVERY == 0:
        screen.value = _jpeg(f)
        progress.value = "<b>跑中</b>｜第 %d 步｜模擬時間 %.1f 秒" % (LIVE["t"], LIVE["t"] / 20)


env_mod.Env.step = _step

# ---- 畫面元件 ----
screen = wd.Image(value=_jpeg(np.full((480, 640, 3), 235, np.uint8)), format="jpeg",
                  layout=wd.Layout(width="640px", height="480px", object_fit="contain", flex="0 0 auto"))
progress = wd.HTML("還沒開始")
gate_box = wd.HTML("", layout=wd.Layout(width="430px", margin="0 0 12px 16px", flex="0 0 auto"))
result_box = wd.HTML("")
video_box = wd.Output()

PRESETS = [
    ("M6 螺絲｜ACT｜閘門開：滑掉兩次、重抓，最後進杯", "nominal-500000", "act", True),
    ("M6 螺絲｜ACT｜閘門關：同一顆，沒有閘門會掉在桌上", "nominal-500000", "act", False),
    ("茶包｜ACT｜閘門開：辨識沒把握，送到待確認盤", "nominal-520100", "act", True),
    ("茶包｜ACT｜閘門關：同一個，沒有閘門會掉在桌上", "nominal-520100", "act", False),
    ("海綿｜ACT｜閘門開：放進非食品盒", "nominal-520000", "act", True),
    ("紅白格子桌布上的海綿｜ACT｜閘門開", "cloth-520003", "act", True),
    ("沒看過的 M8 螺栓｜ACT｜閘門開", "unseen-560001", "act", True),
    ("沒看過的棉花糖（食品）｜規則式｜閘門開", "unseen-570000", "rule", True),
]
preset = wd.Dropdown(options=[(p[0], i) for i, p in enumerate(PRESETS)] + [("自己輸入回合編號", -1)], value=0,
                     description="要看哪段", layout=wd.Layout(width="620px"), style={"description_width": "80px"})
ep_box = wd.Text(value=PRESETS[0][1], description="回合編號", layout=wd.Layout(width="300px"),
                 style={"description_width": "80px"})
pol_box = wd.ToggleButtons(options=[("ACT", "act"), ("規則式", "rule"), ("示範員", "oracle")], value="act",
                           description="策略", style={"description_width": "50px", "button_width": "80px"})
gate_chk = wd.Checkbox(value=True, description="閘門開", indent=False, layout=wd.Layout(width="100px"))
speed = wd.ToggleButtons(options=[("即時", 1.0), ("2 倍速", 2.0), ("最快", 0.0)], value=1.0,
                         description="速度", style={"description_width": "50px", "button_width": "80px"})
go = wd.Button(description="開始", button_style="primary", layout=wd.Layout(width="120px"))
replay = wd.Button(description="重播", layout=wd.Layout(width="120px"))


def _on_preset(ch):
    i = ch["new"]
    if i is not None and i >= 0:
        _, eid, pol, g = PRESETS[i]
        ep_box.value, pol_box.value, gate_chk.value = eid, pol, g


preset.observe(_on_preset, names="value")


def _show_log():
    td = "<td style='padding:3px 8px;white-space:nowrap;vertical-align:top'>"
    rows = "".join(
        "<tr>%s%.1f 秒</td>%s%s</td>%s<b>%s</b></td><td style='padding:3px 8px;vertical-align:top'>%s</td></tr>"
        % (td, t / 20, td, STAGE.get(s, s), td, DECISION.get(d, d), reason_text(rs)) for t, s, d, rs in LIVE["log"])
    note = "" if LIVE["gate_on"] else "<p style='color:#a8481a;margin:0 0 6px'>閘門關著：下面的判斷只記錄，不會擋。</p>"
    gate_box.value = ("<h4 style='margin:0 0 6px'>閘門的判斷</h4>" + note +
                      "<table style='border-collapse:collapse;font-size:14px;width:100%'>"
                      "<tr style='background:#14213d;color:#f7f5f0'><th style='padding:3px 8px'>時間</th>"
                      "<th style='padding:3px 8px'>時間點</th><th style='padding:3px 8px'>判斷</th>"
                      "<th style='padding:3px 8px'>原因</th></tr>" + rows + "</table>")


def _official(eid, pol, g):
    s = EPS[eid]["set"]
    p = os.path.join(W, "results", "episodes", s, "%s_gate-%s" % (pol, "on" if g else "off"), eid + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def _compare(rec, off):
    if off is None:
        return "正式考試沒有這個組合（例如示範員只考閘門關），沒辦法對帳。"
    diffs = [k for k in ("decision", "reasons", "where", "success", "n_attempts", "n_blocks") if off.get(k) != rec.get(k)]
    if [(c["stage"], c["decision"]) for c in off["gate_calls"]] != [(c["stage"], c["decision"]) for c in rec["gate_calls"]]:
        diffs.append("閘門判斷的順序")
    if not diffs:
        return "<b style='color:#2559c4'>跟正式考試的紀錄一模一樣</b>（落點、閘門每一次的判斷、重抓次數都相同）。"
    return "<b style='color:#b00'>跟正式考試的紀錄不一樣：</b>" + "、".join(diffs)


def _save_video(eid, pol, g):
    folder = os.path.join(W, "看模擬_影片")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%s_%s_gate-%s.mp4" % (eid, pol, "on" if g else "off"))
    try:
        iio.imwrite(path, np.stack(FRAMES), fps=20, codec="libx264", plugin="pyav", out_pixel_format="yuv420p")
    except Exception:
        iio.imwrite(path, np.stack(FRAMES), fps=20, codec="libx264", plugin="pyav")
    return path


def run_one(_=None):
    eid = ep_box.value.strip()
    if eid not in EPS:
        result_box.value = "<p style='color:#b00'>找不到回合「%s」，請檢查編號，例如 nominal-500000。</p>" % eid
        return
    ep, pol, g = EPS[eid], pol_box.value, gate_chk.value
    go.disabled = replay.disabled = True
    FRAMES.clear()
    LIVE.update(log=[], t=0, gate_on=g, speed=speed.value, t0=time.time())
    _show_log()
    video_box.clear_output()
    result_box.value = "<p>跑中：%s｜%s｜閘門%s｜回合 %s</p>" % (
        OBJ.get(ep["obj"], ep["obj"]), POLICY[pol], "開" if g else "關", eid)
    t0 = time.time()
    try:
        rec = RUNNER.run(ep, pol, g)
    finally:
        go.disabled = replay.disabled = False
    secs = time.time() - t0
    progress.value = "<b>跑完了</b>｜一共 %d 步（模擬時間 %.1f 秒），實際花了 %.0f 秒" % (LIVE["t"], LIVE["t"] / 20, secs)
    if rec["success"]:
        ok = "成功"
    elif rec["where"] == "confirm":
        ok = "沒放進目標盒：閘門沒把握，送到待確認盤交給人（考試算沒成功，但沒有放錯盒）"
    elif rec["decision"] == "ABSTAIN" and rec["n_attempts"] == 0:
        ok = "閘門判斷不出手，物件留在原地交給人（考試算沒成功，但沒有放錯盒）"
    elif rec.get("wrong_box"):
        ok = "沒成功：放錯盒"
    else:
        ok = "沒成功"
    result_box.value = (
        "<h4 style='margin:12px 0 6px'>結果：%s</h4>" % ok +
        "<p>物件：%s｜應該放進：%s｜最後在：<b>%s</b></p>" % (
            OBJ.get(rec["obj"], rec["obj"]), WHERE.get(rec["target"], rec["target"]), WHERE.get(rec["where"], rec["where"])) +
        "<p>閘門最後的判斷：%s（%s）｜重抓 %d 次</p>" % (
            DECISION.get(rec["decision"], rec["decision"]), reason_text(rec["reasons"]), rec["n_blocks"]) +
        "<p>對帳：%s</p>" % _compare(rec, _official(eid, pol, g)))
    path = _save_video(eid, pol, g)
    with video_box:
        display(wd.Video(value=open(path, "rb").read(), format="mp4", autoplay=False, loop=False, width=640))
        print("影片存在：", path.replace(os.path.expanduser("~"), "~"))


def replay_frames(_=None):
    if not FRAMES:
        return
    replay.disabled = True
    try:
        for i in range(0, len(FRAMES), SHOW_EVERY):
            screen.value = _jpeg(FRAMES[i])
            time.sleep(SHOW_EVERY / 20)
    finally:
        replay.disabled = False


go.on_click(run_one)
replay.on_click(replay_frames)
print("準備好了，往下執行最後一格就會出現選單。")
'''

CODE_UI = r'''# 3. 選一段、按「開始」
display(wd.VBox([
    preset,
    wd.HBox([ep_box, gate_chk]),
    pol_box,
    speed,
    wd.HBox([go, replay]),
    progress,
    wd.Box([screen, gate_box], layout=wd.Layout(display="flex", flex_flow="row wrap", align_items="flex-start")),
    result_box,
    video_box,
]))
'''

MD_FAQ = """## 遇到問題

- **按「開始」沒反應**：上面三格要先依序執行過（Run → Run All Cells）。
- **對帳顯示「不一樣」**：代表程式、模型或門檻跟正式考試時不同了，先不要拿這次的結果當數字。
- **伺服器時間到被關掉**：回到 AUP 首頁重開「MuJoCo (PyTorch) Course」，在終端機貼這一行，左邊才會再出現 `softsort_yd`：

```
ln -sfn ~/softsort_yd /opt/workspace/softsort_yd
```
"""


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


nb = {
    "cells": [md(MD_INTRO), code(CODE_LOAD), code(CODE_TOOLS), code(CODE_UI), md(MD_FAQ)],
    "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = "cell-%d" % i
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", sys.argv[1])
