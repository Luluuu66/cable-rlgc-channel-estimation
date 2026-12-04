# 分層電纜 RLGC 建模與 OFDM 通道估計

本專案使用 MATLAB 計算理想化五層電纜的頻率相依 RLGC、傳輸線頻率響應，並以 OFDM 導頻和最小平方法（LS）估計通道。研究比較兩套健康電纜材料設定，以及不同線長、負載和接收 SNR 下的模擬結果。

## 快速執行

已在 MATLAB R2026a 預發行版執行。從 repo 根目錄開啟 MATLAB，執行下列指令，即可用 repo 附帶的 v2 RLGC 資料重跑 OFDM／LS。

```matlab
addpath(fullfile(pwd, 'research', '03_ofdm_estimation'));
out = run_rlgc_ofdm_ls(fullfile(tempdir, 'cable_rlgc_ofdm_v2'), false, "layered_v2");
```

比較圖、指標和案例資料會寫到 `tempdir` 下的 `cable_rlgc_ofdm_v2`。如要從材料參數重建兩套健康基準，將 MATLAB 目前資料夾切到 `research/01_cable_parameters`，執行 `run_health_baseline_comparison`。

## 程式結構

| 模組 | 負責工作 |
| --- | --- |
| [電纜參數](research/01_cable_parameters/README.md) | 以 Bessel 與 Riccati／RK4 比較串聯阻抗，以徑向分層導納求 G、C，並比較健康基準 v1／v2。 |
| [通道模型](research/02_channel_model/README.md) | 由 RLGC 與源／負載阻抗推導傳播常數、ABCD 矩陣、輸入阻抗及電壓頻率響應。 |
| [OFDM／LS](research/03_ofdm_estimation/README.md) | 比較 LS 估計與模型真值，並產生 600 筆健康 v2 通道觀測與入口阻抗標籤。 |
| [VMD 試驗](research/04_vmd/README.md) | 對健康 v2 案例 A 的 LS 通道幅值做變分模態分解。 |

## 代表結果

![健康電纜 v1 與 v2 的 RLGC 和通道比較](research/01_cable_parameters/results/health_v1_v2/v1_v2_comparison.png)

![分層電纜 v2 的 OFDM／LS 通道估計](research/03_ofdm_estimation/results_layered_v2/rlgc_ofdm_ls.png)

並聯導納假設見[分層 G、C 計算](research/01_cable_parameters/GC_分層計算方式.md)，數值檢查與條件見[分層模型驗證](research/03_ofdm_estimation/LAYERED_VALIDATION.md)。v2 半導電層的頻率相依材料設定參考 [Mugala 等人（2004）](https://doi.org/10.1109/TDEI.2004.1306725)。

目前的 OFDM 研究使用理想循環區塊模型，CP、同步和線性串流尚待整合。電纜參數仍待實物量測校準，老化辨識尚待驗證。
