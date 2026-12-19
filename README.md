# 分層電纜建模、通道估計與阻抗反演

本專案研究能否從電力線通訊的通道量測估計健康 XLPE 電纜的入口阻抗，以及線長超出訓練範圍時，哪些方法仍然有效。MATLAB 建立分層電纜的 RLGC 與傳輸線模型，透過 OFDM 導頻取得含雜訊的通道估計。Python 由此反推 928 個頻點的複數入口阻抗。

**[研究主線與進度](docs/experiment_log/研究主線與進度.md)** · [實驗報告首頁](reports/html/index.html) · [實驗執行順序](experiments/README.md) · [NumPy 模型推論](experiments/channel_blend/README.md)

### 先看結果

截至 2026-12-19，以下結果來自健康電纜模擬。兩列採用不同的線長、負載與評估方式，應在同一列內比較。

| 研究問題 | 評估條件 | 結果與限制 |
| --- | --- | --- |
| [14．訓練範圍內如何選特徵](docs/experiment_log/fair3600.md) | 全頻輸出 LS-SVM，七級 SNR 等權，150 個未參與選參的新線長家族 | 原始通道加全頻 dB 統計的盲測 RMSE 為 **0.14927 Ω**，四頻帶統計為 0.15743 Ω。第二批核對分別為 0.14797 與 0.15817 Ω。優勢主要出現在 0 dB。 |
| [16．跨線長時能否降低誤差](docs/experiment_log/channel_blend.md) | 五次重訓，105 個外推條件涵蓋三段線長、五類負載與七級 SNR | 自適應混合的合併 RMSE 為 **3.9158 Ω**，同等校準資料下的 H² 回歸為 4.1367 Ω。混合只在 57 個條件同時勝過原本三個基準，低電阻仍是弱點。 |

這些結果尚未經實體電纜量測校準。老化辨識與故障定位仍在規劃。詳細條件可查[分頻與外推機制](docs/experiment_log/band_mechanism_study.md)、[相位補償](docs/experiment_log/phase_transfer.md)及[逐條件誤差](results/channel_blend/v1/cells_checked.csv)。

### 離線閱讀與使用

1. 在 GitHub 直接閱讀上方 Markdown，或下載並解壓[完整公開版](https://github.com/Luluuu66/cable-rlgc-channel-estimation/archive/refs/heads/main.zip)，以瀏覽器開啟 `reports/html/index.html`。請保留目錄結構，圖表與連結會用到鄰近的檔案。
2. 首頁收錄實驗 01–06、11–16、相位補償、混合 SNR、第二階段比較與圖集。07–10 為預留項目。只想試用模型時，可解壓[獨立推論包](results/channel_blend/v1/channel_blend_numpy.zip)，用 NumPy 執行隨附的模擬範例。
3. 公開版包含程式、報告、參照資料、結果表與部分可重播範例。完整訓練資料、逐筆預測、模型快取、申請文件與文獻全文留在本機。僅閱讀報告不需要 MATLAB，也不需要啟動訓練或盲測。

[重審與修改紀錄](docs/experiment_log/2026-12-19-review.md) · [未來研究與八個月規劃](docs/experiment_log/2026-12-19-roadmap.md) · [實驗順序和依賴](experiments/README.md) · [前版重跑紀錄](docs/experiment_log/2026-12-12.md)

## 先選研究問題

| 想確認什麼 | 從哪裡開始 | 如何解讀 |
| --- | --- | --- |
| 物理公式、導頻和回歸是否可重播 | 下方 MATLAB 與 Python 主流程 01–06 | 600 筆健康 v2，涵蓋 300 個獨立線長 |
| 模型在短線和 RC 為何失效 | [泛化](docs/experiment_log/generalization.md)、[失效分析](docs/experiment_log/failure_diagnosis.md)、[二埠參照](experiments/11_generalization/two_port.py) | 原測試家族反覆用於探索。物理參照另有名義 RLGC |
| 增加訓練家族能解決什麼 | [3,600 筆學習曲線](docs/experiment_log/learning_curve_3600.md)、[跨條件重算](experiments/11_generalization/coverage.py) | 實驗 12 只評驗證集。實驗 11 的 coverage 另評已看過的泛化案例，資料規模至 3,000 筆 |
| 申請書的 900 m 分界是否值得做 | [相鄰線長配對先導](experiments/13_length_pilot/run.py) | 在 20 dB，原始通道加四帶統計於區間內 1.590 Ω、跨界 4.301 Ω。仍需另一批未見配對做正式驗證 |

## 健康 v2 的三組頻點

| 用途 | 點數 | 間距 | 頻率範圍 | 依據 |
| --- | ---: | ---: | --- | --- |
| RLGC 密集掃頻 | 46,401 | 625 Hz | 1–30 MHz | [健康基準掃頻](matlab/cable_parameters/run_health_baseline_comparison.m) |
| OFDM 正頻導頻與 LS 估計 | 1,857 | 15.625 kHz | 1–30 MHz | [取出導頻對應的 RLGC](matlab/ofdm/load_layered_v2_ofdm_parameters.m) |
| 通道估計與入口阻抗配對 | 928 | 31.25 kHz | 1–29.96875 MHz | [回歸資料生成](matlab/ofdm/run_healthy_v2_regression_600.m) |

64 MHz 是時域取樣率，除以 4,096 點 FFT 得到導頻間距。每隔 25 個掃頻間距取一點，對應零起算的 FFT bin `64:1920`。發送端使用完整導頻，接收端將 32 個符號的 LS 估計取平均，再匯出 `64:2:1918`。30 MHz 參與導頻估計，未列入回歸。每筆 928 個複數拆成實部與虛部共 1,856 個實數，四頻段統計則每段 232 點。

健康 v2 的 [VMD 比較](matlab/vmd/extract_vmd.m)使用 4 個模態，每個模態取峰對峰值與中心頻率，共 8 個特徵。文獻報告中的 6 模態、12 特徵是另一組設定。

已有 MATLAB 主流程輸出時，在 `cable-ml` 執行 `python -B scripts/audit_frequency.py` 可唯讀檢查本機頻率軸。詳見[查核結果與修改清單](docs/experiment_log/frequency_audit.md)。

通道增益採負載端電壓除以訊源開路電壓。每條線長有兩筆負載，模擬中的「家族」代表同一個線長，不能視為不同製造批次或實體電纜。

## 早期基準與第二階段結果（600 筆）

本機[實驗結果圖集](reports/figures/實驗結果圖/index.html)隨報告發布更新。已有實驗 01–06 輸出時，可單獨執行 `python -B scripts/plot_results.py` 重建 PNG 與 SVG。舊環境若缺少 Matplotlib，請先執行 `python -m pip install "matplotlib>=3.5"`。繪圖使用微軟正黑體或 Noto Sans CJK TC。

[第二階段重跑報告快照](docs/experiment_log/phase2.html)可下載後離線開啟。完整流程會產生本機報告 `reports/html/phase2.html`，含實際測試曲線、舊版與新版比較、驗證集選參及雜訊檢查。可單獨執行 `python -B scripts/phase2_report.py` 從重跑產物重建。圖檔存於 `reports/figures/phase2`。

健康 v2 共模擬 300 個家族、600 筆樣本，每筆含 928 個頻點。訓練、驗證、測試分別為 420、90、90 筆，各訊噪比沿用同一組家族切分。下表為 0–30 dB 七種訊噪比混合訓練的部分測試結果，同一批測試電纜會在各訊噪比重複出現。

| 模型與特徵 | 合併測試 RMSE（Ω） |
| --- | ---: |
| LS-SVM，複數通道與分頻段統計 | 2.6984 |
| LS-SVM，複數通道、分頻段統計與幅值 PCA | 2.7424 |
| XGBoost，複數通道 | 3.7634 |
| LightGBM，複數通道 | 3.7667 |

## 從專案根目錄重跑

下列流程重建 01–06 的資料並更新同名產物，建議在獨立副本執行。若只想檢查下載的報告，先在 `cable-ml` 執行 `python -B -m unittest discover -s tests -p test_catalogue.py -v`。完整迴歸測試另需 MATLAB 資料和本機預測。實驗 14 的歷史流程使用獨立快取，請先讀[核對與重現條件](experiments/14_fair_comparison/README.md)。

1. 在 MATLAB 執行下列指令。已使用 R2026a 預發行版。完整入口的相依性檢查列出 MATLAB、Signal Processing Toolbox 和 Wavelet Toolbox。

```matlab
addpath('scripts')
assertSuccess(runtests('tests/layeredChannelTest.m'))
rebuild_matlab
```

第一次執行會依序重建物理模型、健康資料、七種訊噪比和檢查案例。可單獨指定 `rebuild_matlab("physics")`、`"data"`、`"snr"` 或 `"checks"`。若已有正式 600 筆資料，data 階段會在 `results/matlab/` 另建重播目錄，比對觀測、標籤、樣本和切分後沿用原檔。比對失敗時會停止。其他衍生輸出會更新。

2. 在已初始化 Conda 的 PowerShell 執行。已有 cable-ml 時跳過第一行。

```powershell
conda env create -f environment.yml
conda activate cable-ml
python -B scripts/run_all.py --plan
python -B scripts/run_all.py
python -B -m unittest discover -s tests -v
Start-Process reports/html/index.html
```

預設訓練範圍為 01–06。每個階段成功後更新 [實驗報告首頁](reports/html/index.html)，保留其他實驗的入口。Git 保留 [參考資料](datasets/reference) 和[回歸測試的參考指標](tests/reference_metrics.csv)。完整模擬資料與模型輸出需在本機重建。

只跑指定階段可用 `python -B scripts/run_all.py baseline ablation`。已有預測時，可用 `python -B scripts/generate_reports.py` 重算指標與重建可用報告，不重新訓練模型。若只需更新目錄和彙整頁，執行 `python -B scripts/publish.py`。詳見[新增與驗證報告](experiments/README.md#新增與驗證報告)。保有重構前封存檔的本機可另執行 `python -B tests/audit_migration.py` 比對。

### 只重跑申請書的配對先導

先完成 MATLAB 的 physics 和 data 階段，取得 v2 掃頻和 VMD 設定。在根目錄依序執行。先導有獨立資料與結果路徑，重跑會更新先導產物。

```matlab
addpath('experiments/13_length_pilot')
generate_length_pilot
```

```powershell
python -B scripts/run_all.py pilot
```

執行後可看本機[各組誤差](results/13_length_pilot/summary.csv)與[配對區間](results/13_length_pilot/contrasts.csv)。尚未生成模擬資料時，可先跑 `python -B -m unittest discover -s tests -p test_research.py -v` 做數值單元測試。效能量測用 `python -B scripts/benchmark_kernels.py`，只計算 RBF 核矩陣建構時間。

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
