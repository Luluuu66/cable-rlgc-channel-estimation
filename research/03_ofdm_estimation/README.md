# OFDM 收發與 LS 通道估計

`run_rlgc_ofdm_ls.m` 負責四組實驗、OFDM 收發、加雜訊、LS 估計、誤差分析、繪圖與存檔。分層模式使用 `../02_channel_model/layered_channel_model.m`，教學模式使用 `../02_channel_model/plc_channel_demo.m`。

在 MATLAB 開啟本資料夾：

```matlab
out = run_rlgc_ofdm_ls;
% 若要另存一次執行，指定輸出資料夾：
% out = run_rlgc_ofdm_ls(fullfile(pwd,'results_new'));
```

預設使用分層電纜參數，輸出到 `results_layered`；重跑會更新該資料夾的同名結果。比較圖為 `rlgc_ofdm_ls.png`，預設會顯示圖形視窗。舊教學模式可用 `run_rlgc_ofdm_ls("",false,"teaching")`，輸出到 `results_rlgc`。

## 計算分工

1. 本層設定 FFT、取樣率、導頻頻帶、符號數與亂數種子，產生需要計算的頻率點。
2. 通道函數根據頻率與電纜設定回傳 H、ABCD 等物理量。
3. 本層的 `simulate_ofdm_case` 產生 QPSK 導頻、IFFT 發送訊號、通過理想循環通道、加入 AWGN、FFT 接收。
4. `receiver_ls` 只接收 Y 與已知 X，計算 Y/X；通道真值只供模擬與評分。
5. 本層完成平均、誤差檢查、四組比較與輸出。

## 驗證與範圍

2026-11-13 已與重構前保存的四組結果比對；H、平均 LS 及案例 A 各階段訊號差異為 0，從 CSV 比對的誤差指標最大差異約 2.84e-14。驗證輸出另存 `../../tmp/channel_refactor_20261113/results`，沒有覆寫舊結果。詳見 `../../docs/code_structure.md`。

2026-11-13 已接入 `../01_cable_parameters/results/rlgc_parameters.csv`，透過 `../02_channel_model/layered_channel_model.m` 計算分層電纜通道。採 Bessel R、L 與分層徑向導納 G、C；理想循環區塊模型仍未整合 CP、線性串流或硬體。新驗證見 `LAYERED_VALIDATION.md`；`results_rlgc/完整過程.md` 與原 `VALIDATION.md` 為舊教學模式紀錄。

分層模型僅計算有效的 1–30 MHz 共 1857 點。OFDM 的 DC、Nyquist 與頻帶外 bin 未發送訊號，傳輸乘數設為零；負頻率採共軛鏡射。這是未激發 bin 的處理方式，沒有推定頻帶外的電纜響應，也不代表已建立因果時域模型。

2026-11-30 已實跑健康基準 v1 與 v2。v2 使用 `run_rlgc_ofdm_ls("",false,"layered_v2")`，輸出到 `results_layered_v2`。它從 `../01_cable_parameters/results/health_v1_v2/v2_rlgc.csv` 的 46,401 個掃頻點擷取所有對齊的導頻，沿用原本的 FFT、線長、端點阻抗、接收 SNR 與導頻設定。v1 本次重跑另存於 `results_layered_v1`。兩版 OFDM 模擬的三組通道響應均與其掃頻資料在導頻位置的複數值逐點吻合，最大絕對差低於 5×10^-12。

新執行的追蹤結構使用 `Zinput_ohm`，代表模型計算的入口阻抗 Ω；歷史資料中的 `Zin` 保留不變。

若只需背景存圖，可用 `out = run_rlgc_ofdm_ls("",false);`。預設顯示的圖形句柄在 `out.figure_handle`。
