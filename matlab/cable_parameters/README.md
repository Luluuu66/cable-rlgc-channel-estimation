# 分層電纜串聯阻抗：目前研究主線

2026-11-13 已保存 Bessel 解析法與 Riccati／RK4 數值法在 1–30 MHz、1857 個頻點的比較結果。設定與物理假設見 `../../docs/串聯阻抗雙方法比較_設定.md`；數值檢查見 `../../results/matlab/cable_parameters/summary.json`，圖表與完整資料也在同一目錄。

在 MATLAB 將目前資料夾切換到本資料夾後執行：

```matlab
summary = run_impedance_comparison;
```

重跑會更新同名結果。程式從 `../../results/matlab/ofdm/results_rlgc/example_A_subcarriers.csv` 核對頻率點。

## 單獨重跑 v2 的 Bessel 與 RK4 比較圖

在本資料夾執行 `summary = run_v2_method_comparison;`，會直接以 E_ref-L v2 的材料與截面設定重算 1–30 MHz 的 1,857 點。結果寫到 `../../results/matlab/v2_method_results`，包含有上方留白的 `v2_comparison_padded.png`、逐點數據 `v2_data.csv` 與計時及收斂紀錄 `v2_results.json`。

單獨執行時將 `run_v2_method_comparison.m`、`impedance_config_v2.m`、`impedance_config.m`、`solve_impedance.m`、`semiconductor_kappa.m` 放在同一資料夾即可。

用 `run_rk4_accuracy_timing` 可在共同的 0.001% 誤差門檻下比較耗時。程式測試固定每層 16 步與依各層場變化尺度調整的步數，逐點檢查總電阻、電感及內外側與總複數阻抗，再對符合門檻且步數最少的設定與 Bessel 各計時五次。輸出保存於 `../../results/matlab/cable_parameters/health_v1_v2/rk4_accuracy_timing.json` 和 `rk4_accuracy_timing_trials.csv`。先前 `run_v2_method_comparison` 的倍率對應高精度加密設定。

2026-12-03 實跑結果顯示，v2 在 1857 點時，減少步數的 RK4 耗時 0.142 秒，Bessel 耗時 0.172 秒；在 46,401 點時分別為 1.690 秒和 5.148 秒。兩種頻率網格的最大電阻差異皆約 0.000699%。以相同的 v2 幾何、材料與 1–30 MHz 頻帶做大量掃頻時，可設定 `cfg.rk4_step_limits = [16,0.85]` 後以 `solve_impedance(f,cfg,'rk4')` 求解。這組設定中的 16 是每層最少步數，v2 實際分配為芯線 515、內半導電層 16、銅屏蔽 18、外半導電層 16 步。變更截面、材料或頻帶後應重新核對誤差。

目前完成範圍為理想化分層截面的串聯阻抗 z、R 與 L；2026-11-13 已接入理想循環 OFDM／LS，詳見 `../ofdm/LAYERED_VALIDATION.md`；老化辨識與實體量測驗證尚未完成。

## 並聯導納與 G、C 計算方式

2026-11-30 的健康基準比較可執行 `run_health_baseline_comparison`。輸出放在 `../../results/matlab/cable_parameters/health_v1_v2`，兩版都以 625 Hz 間距掃描 1–30 MHz，並在 1857 個 OFDM 導頻點用 RK4 核對 Bessel 的串聯阻抗。三組通道條件依序為 A（500 m、50 Ω）、B（1000 m、50 Ω）、C（500 m、100 Ω），源阻抗皆為 50 Ω。

兩版沿用同一組 Config 607 理想化截面，XLPE 厚 5.588 mm，內、外半導電層厚度分別取 0.1524、0.6350 mm。v2 的半導電層使用 [Mugala 等人（2004）式（4）、表 2](https://doi.org/10.1109/TDEI.2004.1306725) 中 Cable 1 金電極的 con／ins 擬合，可在 [Mugala 博士論文表 5.1](https://kth.diva-portal.org/smash/get/diva2%3A14437/FULLTEXT01.pdf) 核對。v2 的 XLPE 複相對介電常數使用提供的設定 2.25−j0.001，鋁／銅電阻率使用提供的 25 °C 值。兩版的尺寸與材料來自參考資料，電纜樣品仍待量測校準。

方法與材料設定見 [GC_分層計算方式.md](GC_分層計算方式.md)。使用內半導電層、XLPE、外半導電層的同心圓柱徑向模型，將各層徑向阻抗串聯後取倒數，得到每單位長度並聯導納 y，再取 G=Re(y)、C=Im(y)/(2πf)。頻率沿用 1–30 MHz 的 1857 點；XLPE 的複介電常數已包含指定損耗，不重複加入相同損耗項。

2026-11-13 已在 MATLAB 執行 `run_admittance_calculation`，完成 1857 點 G、C 計算、均勻介質與理想半導電層極限、分層電壓和及被動性檢查。`solve_admittance.m` 為計算函數；`../../results/matlab/cable_parameters/admittance.csv`、`admittance.mat`、`admittance.png` 與 `admittance_summary.json` 保存結果。`../../results/matlab/cable_parameters/rlgc_parameters.csv` 合併相同設定下已保存的 Bessel R、L 與本次 G、C。已接入理想循環 OFDM／LS，結果見 `../ofdm/results_layered`。

## 阻抗命名與單位

`solve_impedance` 第一輸出仍為三欄矩陣，順序未改：

| 欄 | 變數 | 物理意義 | 單位 |
|---|---|---|---|
| 1 | zInner | 芯線與內半導電層的串聯貢獻 | Ω/m |
| 2 | zOuter | 屏蔽回流與外半導電層的串聯貢獻 | Ω/m |
| 3 | zSeries | 內外貢獻加上中間磁場電感的總串聯阻抗 | Ω/m |

第二輸出的 `info.column_names`、`info.units` 提供欄位名稱與單位。原內部變數 `zin`、`zout` 已改為 `zInner`、`zOuter`。

通道模型的 `Zinput_ohm` 是整條線接上負載後的入口阻抗，單位 Ω。目前由教學 RLGC 算得，尚未使用這裡的分層結果，也並非量測值。
