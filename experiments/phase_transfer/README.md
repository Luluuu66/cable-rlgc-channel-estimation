# 通道相位補償與跨線長測試

目的為固定健康 v2 電纜的物理條件，以全新生成的資料檢查原版 LS-SVM、相位補償與逐頻 H² 回歸。事前比較、樣本數理由與解讀範圍見[實驗規格](protocol.md)，結果見[報告](../../docs/experiment_log/phase_transfer.md)和[離線互動表](../../reports/html/phase_transfer.html)。

## 執行

在專案根目錄使用 cable-ml 環境。本次使用 Python 3.12.14、NumPy 1.26.4、SciPy 1.13.1、threadpoolctl 及專案原有的 src 模組。從根目錄依序執行下列 PowerShell 命令。每個步驟成功後再執行下一步，保留斷言檢查，請勿加 -O。

~~~powershell
conda activate cable-ml
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B experiments/phase_transfer/checks.py -v
python -B experiments/phase_transfer/prepare.py
python -B experiments/phase_transfer/run.py
python -B experiments/phase_transfer/evaluate.py
python -B experiments/phase_transfer/verify.py
python -B experiments/phase_transfer/report.py
~~~

預設目錄為 results/phase_transfer/v1。這次已建好並鎖定，無需再執行 prepare.py。若只想驗證現有資料，直接執行 verify.py 即可。若要從頭重算同一份資料，請選**全新目錄**，例如以下命令。換資料夾不會改變設計或雜訊。固定根種子下的重跑只能核對結果，不能算作新的獨立驗證。

~~~powershell
$out='results/phase_transfer/repeat01'
python -B experiments/phase_transfer/prepare.py $out
python -B experiments/phase_transfer/run.py --out $out
python -B experiments/phase_transfer/evaluate.py $out
python -B experiments/phase_transfer/verify.py $out
python -B experiments/phase_transfer/report.py $out docs/experiment_log/phase_transfer_repeat01.md reports/html/phase_transfer_repeat01.html
~~~

- prepare.py 只用新訓練與驗證資料選參。舊的 length_pilot.mat 僅用於還原既有結果的檢核，若本機無該檔就保留缺少的註記。準備階段也檢查可取得的歷史線長。資料和模型設定、主要原始碼及 SHA-256 都記錄於 locked.json。
- run.py 先寫入 inference.json，記錄選參結果及推論和統計程式雜湊。推論每批以完整檔寫入，中斷可用同一個命令接續缺少的批次。全部 35 批完成後才產生 complete.json。程式內未限制測試資料的檔案存取權限，屬流程上的分離。
- evaluate.py 核對封存後輸出數值。verify.py 直接用原始平方誤差重算 350 格，改以增廣方程與複數最小平方抽查預測，並直接重抽索引核對四個主要區間。report.py 確認驗證過的統計檔案與封存記錄一致才產生報告。
- checks.py 在合成輸入上檢查相位旋轉、複數斜率、原有 LS-SVM 與獨立方程的一致性、查詢間獨立性、阻抗公式、亂數分流和誤差彙整。

## 模型與可用資訊

每一列含 928 個複數通道估計值。E 與 P 都將其實部、虛部拼接為一組，另以四段連續的 232 點 dB 幅度均值及標準差作為第二組。每一維單獨用訓練資料標準化，每一組除以該組維度的平方根，合併後再除以 √2。兩者都使用高斯核 exp(−d²/(2w²)) 與不受懲罰的截距。

- E 直接預測入口阻抗 Z。P 在每個頻點先扣除訓練集阻抗均值 b，將目標轉為 (Z−b) exp(−2j arg H)。對查詢值乘回 exp(2j arg H) 後加回 b。這是利用反射相位的輸出轉換，未做時間同步校正。
- H2 每個頻點各自以複數最小平方法擬合 Z = a + cH²，使用相同觀測與訓練標記。
- 訓練資料只含純電阻。推論三者均無線長、負載、RLGC 或理想通道。matched 分析額外知道 SNR 類別以便選模型。兩種 LS-SVM 各有 77 組設定，驗證參數網格來自 configs/models/lssvm.yaml。E 和 P 在 fixed20 共用相同核參數，matched 則分開選。
- 線長參數以 m 為單位，電阻及阻抗以 Ω 為單位。RC 和 RL 是 25–100 Ω 電阻串接理想電容或電感，在 10 MHz 的電抗各為 −25 Ω 和 +25 Ω。接收訊噪比是整段時域波形的功率比。

## 觀測與誤差

固定的 v2 RLGC 表由 datasets/reference/01_cable_parameters/results/health_v1_v2/v2_rlgc.csv 讀入。訊源內阻 50 Ω，H 是負載電壓與開路源電壓之比，Z 是入口阻抗。傳輸線方程另用 ABCD 電路矩陣核對。FFT 長度 4096、取樣率 64 MHz。正頻 1,857 個導頻涵蓋 1 至 30 MHz，取第 1、3、…、1855 個，共 928 點，最後一個在 29.96875 MHz。

採實數 OFDM、正負頻鏡射與單位模 QPSK。令 N 為 FFT 長度，M 為符號數，S 為所有正頻導頻 |H|² 的總和。在無同步誤差、理想週期通道及白高斯雜訊下，Parseval 給出接收信號功率 2S/N²。每個非直流正頻 FFT 係數的實部、虛部雜訊變異數各為時域雜訊變異數的 N/2 倍。除以單位模導頻只旋轉雜訊。M=32 個符號取平均後，每一分量的變異數為 S·10^(−SNR/10)/(NM)。因此可直接抽樣平均 LS 觀測。prepare.py 另用 160 組完整時域 FFT 模擬檢查能量與誤差尺度。

每條樣本的 MSE 是 928 點 |估計值−真值|² 的算術平均。先合併指定條件、五個獨立重訓、180 個測試組與每組兩筆，再開根號得到 RMSE。每次重抽測試組時同一組上所有條件一起取用。組間 P95 先對單組合併兩個取值、重訓及所選條件後開根號，再取 180 組的第 95 百分位。

## 檔案及逐筆重建

在 [v1](../../results/phase_transfer/v1/) 中，development.csv 每列一個開發線長。test.csv 每列一組線長和兩個電阻取值。design.npz 含浮點設計，grid.csv 有 5,390 筆驗證分數。根種子 202612190157，各階段用 PCG64 按用途、重訓或測試條件分流。

| 檔案 | 用途 |
|---|---|
| summary.csv | C1、C2、線長、負載、SNR 與各類彙總。只有固定訓練的主要兩組包含校正區間 |
| cells.csv | 兩種訓練設定 × 五個線長區間 × 五類負載 × 七級 SNR。gain_E、gain_H2 均為對照減 P |
| fits.csv | 各次獨立訓練的分組 RMSE |
| rotation.csv | 20 dB 純電阻的相位倍數對照 |
| fit*_snr*.npz | 每個訓練批次與測試 SNR 一檔，共 35 檔 |
| verified.json | 交叉檢核數量、最大數值差、雜訊功率範圍及統計檔雜湊 |

分批檔內 mse 與 bin_1MHz 的軸依序是線長區間、負載類別、訓練方式、方法、測試組、兩個負載取值。前四軸順序見 simulation.py 的 LENGTH、LOAD、ARM、METHOD。mse 以雙精度計分，bin_1MHz 為節省空間只保留第一個頻點的複數單精度預測，sha256 為每組完整雙精度預測的雜湊。20 dB 批次另有 rotation 及固定訓練 C1 的完整單精度曲線 C1_spectra。

全部雙精度預測約需 28 GB，因此其他條件採用可重播保存。以下範例匯出第二批重訓在 900–1,000 m、串聯 RC、10 dB 的逐 SNR 模型。目的檔須尚未存在。重建使用既有訓練與查詢種子，比對每個方法的完整 SHA-256 與逐筆 MSE，通過後才輸出。若變動 Python 函式庫或數值運算環境，浮點末位可能不同，嚴格雜湊核對可能不通過。

~~~powershell
python -B experiments/phase_transfer/run.py --replay results/phase_transfer/v1/example.npz --fit 2 --snr 10 --load RC --lower 900 --arm matched
~~~

輸出 H、Z、E、P、H2 均為 360 × 928 的複數雙精度陣列，附 freq_hz、length_m、resistance_ohm、snr、fit、protocol、load。每兩列為同一測試組。固定模型請指定 --arm fixed20，訓練次序 --fit 為 1 到 5，--lower 使用區間下界。
