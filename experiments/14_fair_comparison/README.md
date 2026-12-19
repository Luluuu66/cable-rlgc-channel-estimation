# 實驗 14｜健康電纜模型與特徵比較

[事前規格與偏離](../../docs/experiment_log/fair3600_plan.md) · [結果](../../reports/html/fair3600.html) · [資料稽核與套件版本](../../results/14_fair_comparison/audit.json)

## 核對現有實驗

從專案根目錄使用 cable-ml 環境。前兩行檢查兩批已保存的預測雜湊、驗證選擇及家族損失。後三行重建報告、更新目錄並執行測試。這組指令不重新訓練，也不讀取盲測阻抗標籤。保留原始 v2 資料、實驗 14 結果和 `D:/cable_fair_3600_local` 的模型、預測及投影快取。

```powershell
python -B experiments/14_fair_comparison/verify.py
python -B experiments/14_fair_comparison/verify.py --replica
python -B experiments/14_fair_comparison/report.py
python -B scripts/publish.py
python -B -m unittest discover -s tests -p test_catalogue.py -v
```

鎖定時的 `report.py` 保存在 [程式快照](../../results/14_fair_comparison/report_at_lock.py.txt)，可比對 [lock.json](../../results/14_fair_comparison/lock.json) 的 SHA-256。評分後在報告加入分訊噪比判讀、差值區間與共用基底的誤差占比。未更改模型、特徵、選擇及評分規則。每批的 `sealed.json` 記錄預測雜湊，`blind_loss.npz` 每項為 7 級 SNR × 150 個家族的均方誤差，已先平均兩個負載與 928 個頻點。

## 從頭重現歷史結果

以下為原始分階段流程的循序執行方式。使用隔離副本與空的結果、快取目錄。快取位置由 common.py 和 finish.py 共同指定，僅複製專案仍會共用原本的 D 槽。保留原實驗，避免各程式接續舊快取。相同種子只能重現原測試，新的確認性試驗需另訂計畫及樣本。

需要 `datasets/healthy/v2_3600_32sym`、`datasets/processed/vmd.mat`、`datasets/processed/length_pilot.mat` 及 `results/12_learning_curve/extended3600/stage_3600.npz`。先建立空的 `results/14_fair_comparison`。由 MATLAB 在專案根目錄執行下列函式，第二行只重現 VMD 收斂診斷，延長迭代的輸出不參與評分。

```matlab
addpath('experiments/14_fair_comparison'); prepare_vmd
repair_vmd
make_replica
```

再從專案根目錄逐步執行，每步確認成功才繼續。共同輸出中的 LS128 為四組全頻預測的正交投影，因此 27 次擬合可評估 16 組共同輸出及 15 組全頻輸出。另有訓練平均與投影下限兩項診斷。

```powershell
python -B experiments/14_fair_comparison/common.py dev vmd blind blind_vmd
python -B experiments/14_fair_comparison/kernel.py dev E A H_db db complex H_complex S G P short full D B C F
python -B experiments/14_fair_comparison/trees.py dev A E H_db D
python -B experiments/14_fair_comparison/audit.py
```

核對收斂紀錄、分割、投影和實驗 12 基準後，歷史流程以 `python -B experiments/14_fair_comparison/finish.py` 收尾。這一步會鎖定驗證選擇、完成兩批預測及封存、讀取標籤評分、計算家族配對區間、驗證與發布。此程式會等待前置檔到齊，不屬於例行報告重建指令。
