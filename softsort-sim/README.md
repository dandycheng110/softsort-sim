# SoftSort-Sim

在 MuJoCo 模擬裡，讓 SO-101 手臂撿硬的小零件、分揀軟的物件，並在每次出手前後加一道決定性的品質閘門：不確定就不硬做（ABSTAIN），沒夾穩就鬆開重抓（BLOCK）。訓練與評測都在 AMD ROCm（Radeon 8060S，Ryzen AI MAX+ PRO 395）上執行；結果存成 SHA-256 釘選的 JSON，任何一台沒有 GPU 的電腦都能重驗。

這是 115-1 交大 ICT 微學分「Physical AI：機器人策略訓練入門（MuJoCo × PyTorch on ROCm）」的期末專題模擬版。

## 先講限制

- 全部是模擬。數字不代表真手臂的成功率。
- 手臂用 MuJoCo Menagerie 的官方 SO-101 模型（`assets/so101`，Apache-2.0，原檔沒有修改），模擬時再由 `softsort/scene.py` 加上指尖墊片；真手臂沒有這組墊片。
- 軟物件是 MuJoCo flex（`dof="trilinear"`），只有 8 個控制點，不能表現局部凹陷或撕裂。
- 物件位置來自空桌參考照的差異；物件名稱由一個在 ROCm 上訓練的小型 CNN 判斷（同一個模擬世界的照片）。提案原本用的 OWLv2 零樣本辨識，在模擬畫面上只對 36% 到 44%（比較紀錄在 `eng/`）。
- 雲端主機是課程的 AUP Learning Cloud（strix-halo 節點）。它算不算「課堂發的主機」，要以助教的說法為準。

## 資料夾

```
softsort/            程式本體
  catalog.py         12 種物件（6 硬、6 軟；各有 1 到 2 種「訓練沒看過」的物件模型）、容器、扇形工作區
  scene.py           產生 MJCF 場景（官方 SO-101 + 桌子 + 容器 + 相機 + 物件）
  robot.py           反向運動學、夾爪開口模型
  env.py             模擬環境（20 Hz 控制）
  expert.py          示範員（腳本規劃器），也是「規則式」對照組
  perception.py      空桌參考照定位 + 物件辨識（小型 CNN；也保留 OWLv2 的三種用法供比較）
  policy_act.py      ACT（LeRobot）推論包裝
  gate.py            品質閘門（只用標準函式庫）
  metrics.py         指標（只用標準函式庫）
  runner.py          單一回合：感知 → 閘門 → 策略 → 夾持檢查 → 結果
scripts/             各步驟的指令（見下）
configs/protocol.json  固定考卷：每一回合由種子決定
configs/gate.json      閘門門檻（由校準集決定後鎖定）
validate.py          重驗器（只用標準函式庫）
results/             公開的結果（每回合一個 JSON + MANIFEST）
models/              ACT 權重（任務 A、B）與物件辨識 CNN
data/                示範資料集（LeRobot v3）
eng/                 開發過程的紀錄；eng/run1/ 是第一次正式考試的完整結果
```

## 版本（雲端實際使用）

Python 3.12.3、torch 2.9.1+rocm7.13.0（HIP 7.13）、mujoco 3.9.0、lerobot 0.5.0、transformers 5.3.0、numpy 2.2.6。ACT、CNN 的權重指紋記在 `results/ENV.json`。OWLv2（`google/owlv2-base-patch16-ensemble`，從 Hugging Face 下載）只用在辨識方法的比較，正式考試沒有用到。

## 從頭重跑（在 ROCm 主機上）

這段會覆蓋 repo 附的 `data/`、`configs/gate.json` 和 `results/`。先把整個資料夾複製一份再跑；用 git clone 下載的，可以用 `git checkout -- .` 還原。

```bash
export MUJOCO_GL=egl HF_HUB_OFFLINE=1
# 1. 示範（只保留示範員成功的回合）
python3 scripts/record_demos.py A data/softsort_A 30      # 也可以直接用 data/ 裡已錄好的
python3 scripts/record_demos.py B data/softsort_B 35
# 2. 訓練 ACT（兩個任務各一個模型）
lerobot-train --dataset.repo_id=local/softsort_A --dataset.root=data/softsort_A --policy.type=act \
  --policy.device=cuda --policy.push_to_hub=false --policy.chunk_size=20 --policy.n_action_steps=10 \
  --policy.dim_model=256 --policy.dim_feedforward=1024 --policy.n_encoder_layers=4 --policy.n_decoder_layers=1 \
  --policy.optimizer_lr=1e-4 --batch_size=64 --steps=20000 --seed=1000 --output_dir=train/act_A --wandb.enable=false
#    （任務 B 把 A 換成 B、--seed=2000）
# 3. 物件辨識：訓練小型 CNN（並與 OWLv2 的三種用法比較）
python3 scripts/train_classifier.py perception 160
python3 scripts/build_exemplars.py perception 4 6      # 只用來產生比較數字
# 4. 校準集與扇形地圖 → 鎖定閘門門檻
python3 scripts/evaluate.py raw --sets calib,sector --gate /nonexistent --clf perception/cropnet.pt \
  --act-a train/act_A/checkpoints/last/pretrained_model --act-b train/act_B/checkpoints/last/pretrained_model
python3 scripts/calibrate_gate.py raw configs/gate.json
# 5. 正式考試（固定考卷，門檻已鎖）
python3 scripts/evaluate.py raw --sets nominal,cloth,shift,unseen --clf perception/cropnet.pt \
  --act-a train/act_A/checkpoints/last/pretrained_model --act-b train/act_B/checkpoints/last/pretrained_model
# 6. 打包與重驗
python3 scripts/publish.py raw results
python3 validate.py results
```

`evaluate.py` 每完成一回合就寫一個檔案，中斷後重跑會跳過已完成的部分。`scripts/run_eval_pipeline.sh` 把第 4 到 6 步串成一支，但路徑寫死成課程雲端的 `/home/jovyan/softsort_yd`，在別台要先改路徑。

## 重驗（任何電腦，不用 GPU）

```bash
python3 validate.py results
```

會檢查四件事：檔案雜湊、考卷完整、每個閘門判斷可重算、每個指標可重算。全部通過才回傳 0。

## 授權

程式碼：Apache-2.0。`assets/so101` 來自 MuJoCo Menagerie（Apache-2.0，原始授權檔在該資料夾）。
