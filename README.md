# 分層電纜建模、通道估計與阻抗反演

本專案用 MATLAB 建立分層電纜的 RLGC 與傳輸線模型，透過 OFDM 導頻取得有雜訊的通道估計，再用 Python 從頻率響應反推複數入口阻抗。實驗比較 VMD、分頻段統計、PCA 與不同回歸模型，並評估它們在不同訊噪比下的誤差。

[實驗說明](experiments/README.md) · [完整結果與重跑紀錄](docs/experiment_log/2026-12-12.md)

## 目前結果

本機[實驗結果圖集](reports/figures/實驗結果圖/index.html)隨報告發布更新。已有實驗 01–06 輸出時，可單獨執行 `python -B scripts/plot_results.py` 重建 PNG 與 SVG。舊環境若缺少 Matplotlib，請先執行 `python -m pip install "matplotlib>=3.5"`。繪圖使用微軟正黑體或 Noto Sans CJK TC。

健康 v2 共模擬 300 個家族、600 筆樣本，每筆含 928 個頻點。訓練、驗證、測試分別為 420、90、90 筆，各訊噪比沿用同一組家族切分。下表為 0–30 dB 七種訊噪比混合訓練的部分測試結果，同一批測試電纜會在各訊噪比重複出現。

| 模型與特徵 | 合併測試 RMSE（Ω） |
| --- | ---: |
| LS-SVM，複數通道與分頻段統計 | 2.7747 |
| LS-SVM，複數通道、分頻段統計與幅值 PCA | 2.9023 |
| XGBoost，複數通道 | 3.8952 |
| LightGBM，複數通道 | 3.9173 |

## 從專案根目錄重跑

1. 在 MATLAB 執行下列指令。已使用 R2026a 預發行版，變分模態分解（VMD）需 Signal Processing Toolbox。

```matlab
addpath('scripts')
rebuild_matlab
```

第一次執行會依序重建物理模型、健康資料、七種訊噪比和檢查案例。可單獨指定 `rebuild_matlab("physics")`、`"data"`、`"snr"` 或 `"checks"`。若已有正式 600 筆資料，data 階段會在 `results/matlab/` 另建重播目錄，比對觀測、標籤、樣本和切分後沿用原檔。比對失敗時會停止。其他衍生輸出會更新。

2. 在已初始化 Conda 的 PowerShell 執行。已有 cable-ml 時跳過第一行。

```powershell
conda env create -f environment.yml
conda activate cable-ml
python -B scripts/run_all.py
python -B -m unittest discover -s tests -v
Start-Process reports/html/index.html
```

完整執行會在 `reports/html/index.html` 產生六份 HTML 報告的索引。Git 保留 [參考資料](datasets/reference) 和[回歸測試的參考指標](tests/reference_metrics.csv)。完整模擬資料、模型輸出與 HTML 報告會在本機重建。

只跑指定階段可用 `python -B scripts/run_all.py baseline ablation`。已有結果時，可用 `python -B scripts/generate_reports.py` 重建報告。保有重構前封存檔的本機可另執行 `python -B tests/audit_migration.py` 比對。

## 目錄與分工

| 路徑 | 用途 |
| --- | --- |
| [matlab/cable_parameters](matlab/cable_parameters/README.md) | 計算單位長度電阻、電感、電導與電容（RLGC），比較 Bessel 及 Riccati／RK4 方法。 |
| [matlab/channel_model](matlab/channel_model/README.md) | 傳輸線頻率響應與入口阻抗。 |
| [matlab/ofdm](matlab/ofdm/README.md) | 正交分頻多工（OFDM）導頻、最小平方法（LS）通道估計、資料生成。 |
| [matlab/vmd](matlab/vmd/README.md) | 案例 A 分解及批次特徵提取。 |
| datasets/ | healthy 存正式資料與試跑資料，processed 存 VMD 與各訊噪比資料，splits 存家族切分，reference 保留歷史參照。 |
| configs/ | 資料路徑、特徵、訓練和模型設定。使用 JSON 語法的 YAML 子集。 |
| src/ | 資料讀取、前處理、特徵、模型、訓練、評估、視覺化和路徑工具。 |
| experiments/ | 各研究問題的執行入口與報告範本。 |
| results/ | MATLAB 結果、模型預測、驗證及評估指標。 |
| reports/ | html、figures、tables 和 presentations。 |
| scripts/、tests/ | 統一執行入口與回歸測試。 |
| archive/pre_layout_20261212/ | 本機保留重構前的 research 及 SHA-256 清單。 |

## 研究範圍

目前已完成健康電纜模擬與阻抗反演比較。實體電纜量測校準、完整串流同步和老化辨識仍待驗證。

並聯導納假設見[分層 G、C 計算](matlab/cable_parameters/GC_分層計算方式.md)，數值檢查見[分層模型驗證](matlab/ofdm/LAYERED_VALIDATION.md)。v2 半導電層的頻率相依材料設定參考 [Mugala 等人（2004）](https://doi.org/10.1109/TDEI.2004.1306725)。
