# SoftSort-Sim 期末程式包

115-1 交大 ICT 微學分「Physical AI：機器人策略訓練入門（MuJoCo × PyTorch on ROCm）」的期末專題（模擬版）。SO-101 手臂在 MuJoCo 模擬裡撿硬零件、分揀軟物件，出手前後各加一道品質閘門。訓練和考試都在 AMD ROCm 上跑。

## 內容

| 資料夾 | 內容 | 說明 |
|---|---|---|
| `softsort-sim/` | 程式、訓練好的模型、示範資料、1,900 回合的考試結果 | [softsort-sim/README.md](softsort-sim/README.md) |
| `220/` | 在 220 教室課堂主機重考整份考卷，再跟雲端成績逐回合對照的腳本 | [220/README_220.md](220/README_220.md) |

報告原稿不在這個 repo。真手臂撿螺絲的程式也不在這裡。

## 下載

- 沒有 git：在這個頁面按綠色的「Code」→「Download ZIP」，再解壓縮。外層資料夾會叫 `softsort-sim-main`（Windows 的「全部解壓縮」可能會再多包一層同名資料夾）。
- 有 git：

  ```bash
  git clone https://github.com/dandycheng110/softsort-sim.git
  ```

整包約 100 MB，大部分是模型權重和手臂的 3D 模型檔。

## 下載後先驗一次（任何電腦，不用 GPU）

進到外層資料夾裡的 `softsort-sim/`，執行：

```bash
python3 validate.py results
```

Windows 把 `python3` 換成 `py` 或 `python`。這支只用 Python 內建的函式庫，會檢查檔案雜湊、考卷完整、每個閘門判斷和每個指標都能重算，四項都過才回傳 0。

`results/` 裡的檔案都用 SHA-256 釘住，用編輯器打開再存檔就會驗不過。

## 哪台電腦能跑什麼

- 一般的 Mac、Windows 筆電：只能跑上面的 `validate.py`，或看程式和結果檔。
- 其他程式（模擬、訓練、考試）要 Linux 加上 AMD ROCm（或 NVIDIA CUDA）的 GPU，例如 220 教室的課堂主機。
- `softsort-sim/notebooks/` 和 `softsort-sim/scripts/run_eval_pipeline.sh` 寫死了課程雲端的路徑（`/home/jovyan/softsort_yd`），只能在當時的雲端環境用。要重考請用 `220/run_220.sh`。

## 在課堂主機重考

照 [220/README_220.md](220/README_220.md) 從第 3 步開始做。第 1、2 步是給隨身碟壓縮檔用的，從 GitHub 下載就不用做。說明裡的 `softsort_220/` 指的是同時有 `220/` 和 `softsort-sim/` 的那一層，也就是下載下來的外層資料夾；docker 指令裡 `-v` 的路徑也要跟著換。

## 授權

Apache-2.0，見 [LICENSE](LICENSE)。`softsort-sim/assets/so101` 是 MuJoCo Menagerie 的 SO-101 模型，照該資料夾裡的授權檔（同為 Apache-2.0），原檔沒有修改。
