# 電纜通道模型

`plc_channel_demo.m` 現在只計算教學 RLGC 電纜的物理頻率響應，不包含 OFDM、加雜訊、LS、繪圖或存檔。

研究主線透過 `layered_channel_model.m` 讀入由呼叫端提供的頻率相依 RLGC 表，計算分層電纜的頻率響應。執行入口見 [OFDM／LS 模組](../03_ofdm_estimation/README.md)。本頁其餘段落描述教學模型。

## 輸入與輸出

在 MATLAB 開啟本資料夾：

```matlab
channel = plc_channel_demo;
channel = plc_channel_demo(struct('length_m',1000));
channel = plc_channel_demo(struct('frequency_hz',(1e6:1e6:30e6).'));
```

輸入只包含電纜參數、線長、源／負載阻抗與 `frequency_hz`。未指定頻率時，預設計算 0–32 MHz、間距 15.625 kHz 的非負頻率點。

輸出 `channel` 包含：

- `cfg`：電纜設定。
- `f`、`R`、`L`、`G`、`C`：頻率及每單位長度參數。
- `gamma`、`Zc`：傳播常數與特性阻抗。
- `A`、`B`、`Cmat`、`D`：ABCD 二埠參數。
- `Hpos`：Vload/Vs，包含源阻抗分壓。
- `Zinput_ohm`：模型計算的入口阻抗，單位 Ω，並非實測。
- `zSeries_ohm_per_m`、`yShunt_s_per_m`：每公尺串聯阻抗與並聯導納。
- `parameter_source`：目前為 `teaching_rlgc`，新分層模型尚未接入。
- `checks`：零線長、匹配線路、多重反射與無損極限的物理檢查。

本函數的工作到 `Hpos` 與物理檢查為止。OFDM 與 LS 的入口為 `../03_ofdm_estimation/run_rlgc_ofdm_ls.m`。

## 舊介面與結果

2026-11-13 重構後改為單一通道結構輸出；舊的 `[result,trace]`、`snr_db`、`seed`、`nfft`、`make_plot` 與 `output_name` 等收發／輸出設定不再屬於此函數。上層實驗已同步調整。

舊的 `results` 已整批搬到 `../../archive/channel_demo_legacy_results`；原 `VALIDATION.md` 保留歷史驗證紀錄。現在呼叫本函數不產生任何檔案或圖形。新的 OFDM／LS 執行結果由上層統一保存。

參數仍為教學假設，尚未接入 `01_cable_parameters` 的分層模型，也尚未由實際線材校正。

輸出欄位 `Zin` 已改成 `Zinput_ohm`，上層程式已同步更新；歷史 MAT 檔保留當時的 `Zin` 欄位。

## 把結果存到 results

執行 `channel = run_channel_model;`，會呼叫純計算函數並將結果存到本資料夾的 `results/`：

- `channel_data.mat`：完整 `channel`，可用 MATLAB 載入。
- `channel_response.csv`：逐頻率的 R、L、G、C、H、輸入阻抗、特性阻抗、傳播常數及 ABCD；複數分成實部／虛部。R、zSeries 為 Ω/m，L 為 H/m，G、yShunt 為 S/m，C 為 F/m，Zinput 與 Zc 為 Ω，gamma 為 1/m；ABCD 的 A、D 無單位，B 為 Ω，Cmat 為 S，H 為電壓比。
- `summary.json`：教學參數來源、設定、頻率範圍與物理檢查。

重跑預設入口會覆寫這三個同名檔案。要保留不同設定，可指定資料夾，例如 `channel = run_channel_model(struct('length_m',1000),"results_1000m");`。

`plc_channel_demo` 專心計算，`run_channel_model` 負責保存物理通道結果；`run_rlgc_ofdm_ls` 負責收發與估計實驗。新 `results/` 不含舊版 OFDM／LS 產物。
