# 只用量測通道的分頻混合

目的為用一筆含雜訊通道自動計算四個比例，混合相位補償 LS-SVM 與 H² 複數回歸，並核對相同資料下的原三種方法。參見[事前規格](protocol.md)、[研究報告](../../docs/experiment_log/channel_blend.md)及[互動表格](../../reports/html/channel_blend.html)。

## 只做推論

[第一批模型](../../results/channel_blend/v1/hybrid_fit1.npz)和 [predict.py](predict.py) 可獨立使用，只需要 NumPy。這一批在讀取測試成績前指定，結果報告則涵蓋五次重訓。這份參數檔包含標準化的模擬訓練通道特徵、核回歸係數、H² 係數與決策樹節點，無需訓練標記、測試清單或 RLGC。讀檔關閉 pickle。固定版本的 SHA-256 為 6cf7c47824111a67f1bdb7fc0014bd5c3e828ff1a3978c34ae058bd4fc36ebcb。

將檔案放在同一個資料夾，在該資料夾執行下列 Python 程式。輸入 H 為一維 928 點或多列複數通道，維度為樣本數 × 928。頻率必須逐點等於 1 MHz + k × 31.25 kHz，k 由 0 到 927，末點 29.96875 MHz。模型使用負載電壓相對開路源電壓的傳輸比。不能直接改用只有幅度的 dB 曲線或未校準的其他端點。

~~~python
from predict import Predictor
import numpy as np

model = Predictor("hybrid_fit1.npz")
with np.load("channels.npz", allow_pickle=False) as f:
    H = f["H"]
    if "freq_hz" in f:
        np.testing.assert_array_equal(f["freq_hz"].ravel(), model.freq_hz)
Zin, w = model.predict(H)
print(Zin.shape, w.shape)
~~~

Zin 為每列 928 點的複數入口阻抗，單位 Ω。w 為每筆四個依低頻至高頻排列的相位補償權重。每段連續 232 點，界線 1、8.25、15.5、22.75、30 MHz，含下界、不含上界。H² 的權重為 1−w。

也可以在專案根目錄執行命令列版，channels.npz 只需鍵 H，若包含 freq_hz 則會檢查。輸出檔須不存在。未提供真實線長、負載標籤、真實 SNR 及真值阻抗。

~~~powershell
python -B experiments/channel_blend/predict.py results/channel_blend/v1/hybrid_fit1.npz channels.npz prediction.npz
~~~

本次另提供[獨立版壓縮包](../../results/channel_blend/v1/channel_blend_numpy.zip)，內含第一批模型、推論程式、範例通道與使用說明。

## 從頭重算與交叉檢查

在專案根目錄使用 cable-ml。這次為 Python 3.12.14、NumPy 1.26.4、SciPy 1.13.1、scikit-learn 1.5.2、joblib、threadpoolctl。完整流程使用既有 [phase_transfer](../phase_transfer/README.md) 的物理表、專家與先導驗收資料，以及該輪 development.csv 和 test.csv 的歷史線長。使用單執行緒並保留 Python 斷言。

預設 v1 已封存。若只需核對本次數字，執行 audit.py。從頭重算可以改用一個新資料夾，依序執行下列命令。改資料夾仍是相同的資料與種子。只有換全新設計才能做下一次獨立驗證。

~~~powershell
conda activate cable-ml
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$out='results/channel_blend/repeat01'
python -B experiments/channel_blend/fit.py $out
python -B experiments/channel_blend/export_model.py $out
python -B experiments/channel_blend/run.py --out $out
python -B experiments/channel_blend/evaluate.py $out
python -B experiments/channel_blend/audit.py $out
~~~

report.py 以已通過 audit.py 的預設 v1 資料製作 Markdown 和離線 HTML。若要重播 v1 的任一測試條件，下面命令會先核對當時量測與四個主要預測的 SHA-256，以及每筆誤差和權重，才匯出逐頻曲線。輸出檔須不存在。完整實驗使用的 joblib 只應載入可信任的本機產物。獨立推論可直接使用上面的 NumPy 檔。

~~~powershell
python -B experiments/channel_blend/run.py --export results/channel_blend/v1/sample.npz --fit 1 --lower 900 --load RC --snr 10
~~~

在 v1 的模型匯出後，checks.py -v 可另做六項合成與介面檢查。執行 pack.py 會重建獨立模型壓縮包，需先重播第一批 900–1,000 m、RC、10 dB，輸出為 results/channel_blend/v1/replay_RC_10dB.npz。

## 實驗對照

- E、P、H2 是三個原方法。M 以 34 個由通道計算的特徵和四個 ExtraTrees 回歸器調整每條曲線的四帶比例。每個回歸器均使用 64 棵樹和至少四筆的葉節點。擬合只用校準真值與計算出的投影量，推論只看 H 和擬合後的參數。
- F 每個頻帶使用校準資料的最佳固定權重。Half 各半。Scalar 每筆只預測一個比例。Strict 僅用原訓練資料按線長做五折，避免加入額外負載或 SNR 標記。Hplus 將所有標記都用於 H² 訓練。
- Perm 是同格之內的組間權重錯配。Oracle 是已知真值時的每筆每帶理想下限，兩者只作診斷。
- 主要比較使用同一批測試組，先合併 MSE 再開根號。每條線的兩個取值保留配對，跨條件的同組測試亦保留配對。五次重訓獨立建模，雙軸重抽保留訓練批次間變異。更多理由與邊界見 protocol.md。

## 檔案與驗收

正式報告使用 cells_checked.csv。audit.py 保留 cells.csv 的原始分數，對勝次另外做 1e−12 Ω 的浮點平手處理，逐筆差異列在 numerical_ties.csv。全部 175 格合併勝負及主要區間不受影響。

[資料目錄](../../results/channel_blend/v1/) 內的 locked.json 封存程式、資料設計、套件版本、校準設定及五個本機模型，complete.json 列出全部 35 個分批檔雜湊。fit.py 先確認歷史去重、先導重現、完整 FFT、獨立線性方程及真值投影。run.py 先對所有方法完成推論後才取真值，可接續缺少的完整分批檔。audit.py 以另一種通道特徵計算、逐節點決策樹、增廣系統、ABCD 及直接索引重抽查核。

band{i}_snr{dd}.npz 的 i 為 0 至 4 的線長區間索引，dd 為兩位接收 SNR。mse 的軸依序為五類負載、五次重訓、180 個測試組、兩個取值、11 個模型或診斷。最後一軸見 design.METHODS。w、strict 的最後一軸為四個頻帶，scalar 則省略頻帶軸。pred_sha 保存 E、P、H²、M 的雙精度預測雜湊，H_sha 保存量測矩陣的雜湊。900–1,000 m、純電阻、20 dB 另存全部 7,200 條主要預測的 928 點單精度曲線。原始計分皆為雙精度，其他完整曲線用重播保留以節省磁碟。

cells.csv 為 175 個條件，summary.csv 為 26 組合併結果，fits.csv 為各格與各組五次獨立重訓的 1,005 行數值。D_ 為對照減 M，margin 為原三者最低誤差減 M，win 與 fit_wins 為該格合併後及逐批的同時勝負。lo_ 和 hi_ 為逐項 95% 區間，主外推比較的 adjlo_、adjhi_ 為 98.75% 雙軸區間，fixedlo_、fixedhi_ 為只重抽測試組的 98.75% 區間。w1 到 w4 為相位補償在各帶的平均占比。
