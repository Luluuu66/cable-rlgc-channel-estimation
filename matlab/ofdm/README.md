# OFDM 收發與 LS 通道估計

`run_rlgc_ofdm_ls.m` 負責四組實驗、OFDM 收發、加雜訊、LS 估計、誤差分析、繪圖與存檔。分層模式使用 `../channel_model/layered_channel_model.m`，教學模式使用 `../channel_model/plc_channel_demo.m`。

**重現健康 v2 請明確指定 `run_rlgc_ofdm_ls("",false,"layered_v2")`。** 它讀取 `health_v1_v2/v2_rlgc.csv` 的 46,401 點掃頻，按頻率精確選取 1,857 個正頻導頻，寫入 `results_layered_v2`。下方無參數範例使用 `layered` 與 `rlgc_parameters.csv`，兩者導頻數相同，材料設定須另外核對。[健康 v2 的 928 點資料](../../README.md#健康-v2-的三組頻點)由回歸程式另行匯出。

在 MATLAB 開啟本資料夾：

```matlab
out = run_rlgc_ofdm_ls;
% 若要另存一次執行，指定輸出資料夾：
% out = run_rlgc_ofdm_ls(fullfile(pwd,'results_new'));
```

預設使用分層電纜參數，輸出到 `../../results/matlab/ofdm/results_layered`；重跑會更新該資料夾的同名結果。比較圖為 `rlgc_ofdm_ls.png`，預設會顯示圖形視窗。舊教學模式可用 `run_rlgc_ofdm_ls("",false,"teaching")`，輸出到 `../../results/matlab/ofdm/results_rlgc`。

## 計算分工

1. 本層設定 FFT、取樣率、導頻頻帶、符號數與亂數種子，產生需要計算的頻率點。
2. 通道函數根據頻率與電纜設定回傳 H、ABCD 等物理量。
3. 本層的 `simulate_ofdm_case` 產生 QPSK 導頻、IFFT 發送訊號、通過理想循環通道、加入 AWGN、FFT 接收。
4. `receiver_ls` 只接收 Y 與已知 X，計算 Y/X；通道真值只供模擬與評分。
5. 本層完成平均、誤差檢查、四組比較與輸出。

## 驗證與範圍

2026-11-13 已與重構前保存的四組結果比對；H、平均 LS 及案例 A 各階段訊號差異為 0，從 CSV 比對的誤差指標最大差異約 2.84e-14。驗證輸出另存 `../../tmp/channel_refactor_20261113/results`，沒有覆寫舊結果。詳見 `../../docs/code_structure.md`。

2026-11-13 已接入 `../../results/matlab/cable_parameters/rlgc_parameters.csv`，透過 `../channel_model/layered_channel_model.m` 計算分層電纜通道。採 Bessel R、L 與分層徑向導納 G、C；理想循環區塊模型仍未整合 CP、線性串流或硬體。新驗證見 `LAYERED_VALIDATION.md`；`results_rlgc/完整過程.md` 與原 `VALIDATION.md` 為舊教學模式紀錄。

分層模型僅計算有效的 1–30 MHz 共 1857 點。OFDM 的 DC、Nyquist 與頻帶外 bin 未發送訊號，傳輸乘數設為零；負頻率採共軛鏡射。這是未激發 bin 的處理方式，沒有推定頻帶外的電纜響應，也不代表已建立因果時域模型。

2026-11-30 已實跑健康基準 v1 與 v2。v2 使用 `run_rlgc_ofdm_ls("",false,"layered_v2")`，輸出到 `../../results/matlab/ofdm/results_layered_v2`。它從 `../../results/matlab/cable_parameters/health_v1_v2/v2_rlgc.csv` 的 46,401 個掃頻點擷取所有對齊的導頻，沿用原本的 FFT、線長、端點阻抗、接收 SNR 與導頻設定。當時 v1 另存於 `results_layered_v1`。兩版 OFDM 模擬的三組通道響應均與其掃頻資料在導頻位置的複數值逐點吻合，最大絕對差低於 5×10^-12。

新執行的追蹤結構使用 `Zinput_ohm`，代表模型計算的入口阻抗 Ω；歷史資料中的 `Zin` 保留不變。

若只需背景存圖，可用 `out = run_rlgc_ofdm_ls("",false);`。預設顯示的圖形句柄在 `out.figure_handle`。

## 健康 v2 入口阻抗回歸資料

正式批次用來建立健康 v2 電纜的 LS 通道觀測與複數入口阻抗標籤。在 MATLAB 由專案根目錄執行：

```matlab
addpath(fullfile(pwd,'matlab','ofdm'));
run_healthy_v2_regression_600;
% 已有正式資料時，可指定另一個新資料夾重跑。
% run_healthy_v2_regression_600(fullfile(pwd,'tmp','healthy_v2_600_replay'));
```

預設輸出為 `../../datasets/healthy/v2_600_32sym`。程式在檔案讀回與完整重播通過後才發布，指定已存在的輸出資料夾時會停止。8 與 32 符號試跑仍可由 `run_healthy_v2_regression_batch` 產生。

- 300 個家族各均勻抽取一個 500–1,000 m 線長與兩個相異的 25–100 Ω 純電阻負載。家族事先分成訓練、驗證、測試 210／45／45 組，共 420／90／90 筆。之後的雜訊副本透過原 `condition_id` 連回 `family_id`，並查 `split.json` 決定集合。
- 抽樣種子 `20261005` 取自八週計畫。本批在 MATLAB 用 `mt19937ar` 抽樣，`samples.csv` 保留可跨環境重播的實際物理參數。切分沿用試跑的獨立種子 `20261006`。導頻沿用 `20261103`，讓各筆使用同一組 32 符號導頻，固定發送端的變因。雜訊用 `2026100500 + sample_id`，以正式抽樣種子衍生一組可追蹤且與試跑互斥的種子範圍。
- 源阻抗為 50 Ω。目標接收 SNR 20 dB 用每筆無雜訊接收功率設定 AWGN 變異數，實測值隨雜訊實現波動。OFDM 使用 64 MHz 取樣率、4096 點 FFT，模擬完整正頻率 bin 64–1920 與其共軛鏡射。輸出走 32 符號平均，採零起算 bin `64:2:1918`，共 928 點、1–29.96875 MHz、間距 31.25 kHz。
- `observations.mat` 包含複數 `H_est` 和 `H_est_db`。`labels.mat` 包含複數 `Z_in`，單位為 Ω。矩陣皆為 **928 頻點 × 600 筆**。兩檔共用 `freq_hz` 與 `bin_zero_based`，沿用試跑欄向量格式存放 `sample_id`、`condition_id`，另存欄向量 `family_id`。`samples.csv` 以相同的樣本順序存放 ID、抽樣值、種子與切分。
- `validation.json` 保存模型及掃頻檔雜湊、讀回與完整重播驗證結果。`sample_01_channel_and_impedance.png` 顯示一筆通道幅值及入口阻抗實、虛部。
