> 此為重構前的歷史紀錄。現行指令及路徑請看[專案說明](../../README.md)。

# 健康電纜跨訊噪比實驗

目的是區分同一個接收 SNR 下重訓的精度，以及固定 20 dB 模型跨雜訊強度的表現。這是已有測試家族的探索結果。

## 重現

在本目錄執行 MATLAB 的 `generate_snr`，沿用第 03 階段的電纜與 OFDM 模擬及第 05 階段的 VMD 設定。需要第 03、05、06 階段的本機資料、MATLAB Signal Processing Toolbox，以及 Python 的 NumPy、SciPy。接著執行以下指令，會更新 results_v1 內的同名檔。

```powershell
python -B run_snr.py
python -B report.py
```

## 設計

- 0 到 30 dB 每隔 5 dB 取一點，涵蓋等功率雜訊到較低雜訊，並保留原先 20 dB 對照。屬模擬條件，未用現場量測校準。相同樣本沿用同一組高斯雜訊，逐筆核對線性 LS 估測殘差依幅度比例縮放、標籤及頻點一致。
- A、D、E 的定義延續第 06 階段。每一 SNR 對三組各自驗證 77 組參數，共 1,617 組。固定 20 dB 的路徑重用同一份係數、核寬、訓練特徵和標準化參數，不按測試集重新估計尺度。兩條路徑在 20 dB 共用模型。
- 訓練、驗證與測試家族完全分開，所有 SNR 都採用相同分割。測試由含截距的增廣方程求解，再用中心化核方程核對。20 dB 另對照第 06 階段完整複數預測。重抽沿用 10,000 次及種子 42，便於比較，分位數區間未含訓練變異。
- results_v1 收錄每種 SNR 的 data_*.mat、test_*.npz，以及 diagnostics.csv、validation_grid.csv、metrics.csv、per_sample.csv、paired.csv 和離線 HTML。若更換輸入或設計，需另外檢查模板內本輪摘要。原始資料和產物依專案規則僅保留在本機。
