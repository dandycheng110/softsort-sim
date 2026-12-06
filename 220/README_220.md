# 在 220 課堂主機重考 SoftSort-Sim

目的：證明 SoftSort-Sim 的成果在課堂發的 Ryzen AI MAX+ 395 主機上也跑得出來。做法是把雲端考過的整份考卷（1,900 回合）在這台重考一次，再跟雲端的成績逐回合對照。

## 限制

- 只重考，不重新訓練。用的是雲端訓練好的 ACT 模型和物件辨識模型（`softsort-sim/models/`，指紋跟 `results/ENV.json` 一致）。
- 軟體版本跟雲端不同時，ACT 的輸出可能有很小的數值差，少數回合的結果可能不一樣。對照表會把不一樣的回合列出來，照實報告就好。
- 這台要有能用 AMD GPU 的 PyTorch（ROCm 版），還要有 mujoco、numpy、scipy、Pillow、lerobot。

## 資料夾

```
softsort_220/
  softsort-sim/   程式包（跟雲端 ~/softsort_yd/softsort-sim-final 同一份）
  220/
    check_env.py    環境檢查：套件、GPU、離屏繪圖、模型指紋、載入模型跑一步
    run_220.sh      一鍵：環境檢查 → 重驗雲端成績 → 重考 1,900 回合 → 對照
    compare_220.py  對照：逐回合比較 success、decision 等欄位，並重算報告用的指標
  raw_220/        執行後才會出現：重考結果、env_220.json、compare_220.json、run_220.log
```

## 步驟

1. 驗證壓縮檔沒壞：`sha256sum softsort_220.tar.gz`，跟 `softsort_220.tar.gz.sha256` 裡的值一樣才繼續。
2. 解壓：`tar xzf softsort_220.tar.gz`，會得到 `softsort_220/`。
3. 進到有 ROCm PyTorch 的環境（Docker 容器或 venv），切到 `softsort_220/`。
4. 先只跑環境檢查：`python3 220/check_env.py softsort-sim raw_220/env_220.json`。每行開頭是 `[OK ]` 才算過，`[NG ]` 是要補的東西。
5. 全部 OK 後：`bash 220/run_220.sh`。雲端用 6 個 worker 跑正式考卷約 3 分鐘，加上校準和扇形地圖，全部約 4 分鐘。
6. 看最後的對照表：`identical` 是結果跟雲端完全一樣的回合數，`rerun device(s)` 是這次用的 GPU。

中途停掉可以直接再跑一次，已經考完的回合會跳過。

## 從新的容器開始

如果現有的容器沒有 mujoco，又不想動它，可以用有 ROCm PyTorch 的映像開一個新的容器，把資料夾掛進去：

```
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  -v "$HOME/softsort_220:/work" -w /work <有 ROCm PyTorch 的映像> bash
```

補套件時要鎖住現有的 PyTorch，不然 pip 可能把 ROCm 版換成一般版，GPU 就不能用了：

```
python3 - > /tmp/keep_torch.txt <<'EOF'
import importlib
for n in ("torch", "torchvision", "torchaudio"):
    try:
        print(n + "==" + importlib.import_module(n).__version__)
    except Exception:
        pass
EOF
cat /tmp/keep_torch.txt
pip install -c /tmp/keep_torch.txt mujoco==3.9.0 scipy pillow
pip install -c /tmp/keep_torch.txt lerobot==0.5.0      # 已經有 lerobot 就先不要裝，先跑 check_env 看能不能載入模型
```

pip 如果回報版本衝突，代表它想換掉 PyTorch，不要加參數硬裝。補完再跑一次 check_env，`AMD GPU (ROCm)` 那行要是 OK。

已經有 lerobot 的話先別重裝：0.6.1 載入這兩個 ACT 模型測過可以（2026-11-24 在 Mac 上用 CPU 測）。手臂用的那個容器不要動它的 lerobot。
