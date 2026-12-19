# 實驗執行順序

在專案根目錄使用 `python -B scripts/run_all.py`，下表的階段名稱可接在指令後分段執行。分段執行會讀取前序產物，完整重跑請省略階段名稱。

| 階段 | 目錄 | 研究問題 |
| --- | --- | --- |
| baseline | 01_baseline | 平均阻抗、Ridge 線性回歸、LS-SVM、VMD 加 LS-SVM 的起始誤差是多少？ |
| ablation | 02_ablation | 固定模型，分別加入或移除 VMD 與分頻段統計，哪些特徵有貢獻？ |
| pca | 04_pca | 用主成分分析（PCA）壓縮幅值或複數通道，能保留多少預測資訊？ |
| snr | 03_snr | 固定用 20 dB 訓練和每種訊噪比各自訓練，誤差如何改變？ |
| mixed | 03_snr/mixed | 把 0、5、10、15、20、25、30 dB 放在一起訓練，能否提升抗雜訊能力？此階段一併產生 PCA 比較報告。 |
| fusion | 05_feature_fusion | 加入統計與 PCA 的組合後，是否優於各自使用？ |
| trees | 06_model_comparison | 用四組特徵訓練隨機森林、XGBoost 和 LightGBM。 |
| compare | 06_model_comparison | 比較樹模型與 LS-SVM 的測試結果，更新第二階段報告、圖集與全實驗首頁。 |

## 選跑的研究實驗

下表階段由 `python -B scripts/run_all.py 階段名稱` 啟動。加上 `--plan` 可先查看命令。無參數時仍維持上表 01–06。執行器依輸入順序逐項執行，不會自動生成 MATLAB 資料或補跑缺少的階段。

| 階段 | 先備與產物 |
| --- | --- |
| generalization | 完成 mixed。在 MATLAB 先執行 `addpath('experiments/11_generalization'); generate_cases`。再跑此階段重建七種[泛化條件](../docs/experiment_log/generalization.md)，獨立核對 14 列，輸出分頻誤差 |
| diagnosis | 接續 generalization。以非線性反演、輸出投影及訓練替換分析[短線與 RC](../docs/experiment_log/failure_diagnosis.md) |
| two_port | 只需 generate_cases 與 v2 掃頻。比較已知線長及估計線長，輸出 7 種條件乘 5 個延遲的 20 dB 誤差 |
| curve600 | 完成 mixed 後，依 [600 筆](../docs/experiment_log/learning_curve.md) 建立起始驗證曲線 |
| curve1200 | 先 `addpath('experiments/12_learning_curve'); extend1200`。此階段會校驗並回寫新增資料夾中的 CSV 與 split.json，再算[1,200 筆](../docs/experiment_log/learning_curve_1200.md)端點 |
| curve2400 | 完成 curve1200，再於 MATLAB 執行 `extend2400`，接續[2,400 筆](../docs/experiment_log/learning_curve_2400.md) |
| curve3000 | 完成 curve2400，再依序於 MATLAB 執行 `extend3000(2700)` 及 `extend3000(3000)`。計算[兩端與五次中點](../docs/experiment_log/learning_curve_3000.md) |
| coverage | 需 generalization 及前述四批學習曲線結果。固定模型設定，同時核對驗證和舊測試對照、短線、RC。只在實驗 11 輸出，沒有回寫實驗 12 |
| pilot | 獨立分支。依[根目錄說明](../README.md#只重跑申請書的配對先導)生成先導，再選參、配對分析及重算。與 11、12 不互相依賴 |

另有[3,300 及 3,600 筆的驗證曲線與個案分析](../docs/experiment_log/learning_curve_3600.md#重跑)。這一段使用獨立分塊求解器，依該頁的指令執行，未加入預設流程。跨條件的 coverage 目前以 3,000 筆為止。

已生成的學習曲線資料夾要跳過對應的 MATLAB extend 步驟。先核對每批 labels.mat、samples.csv、七個 SNR 檔和 split.json，其中 1,200 筆的 split.json 由 metadata.py 產生。新增家族只進訓練，原驗證和原測試家族不變。

大矩陣會寫入暫存磁碟。3,000 筆時有 19,740 列訓練觀測，僅 float64 核矩陣就需要 3.12 GB。加上特徵與標準化資料約需 3.73 GB，另留作業系統空間。可直接用 `python -B experiments/11_generalization/coverage.py --scratch D:/` 指定有空間的磁碟，或加入 `--through 1200` 只跑前兩個規模。curve2400 與 curve3000 沿用系統暫存目錄，必要時在該次 PowerShell 工作階段將 TEMP 及 TMP 設為空間充足的資料夾。大型實驗請逐一執行。

07_deep_learning、08_fault_detection、09_multitask_learning 和 10_physics_informed 預留給深度學習、故障偵測、多任務學習與物理約束。

## 新增與驗證報告

每個實驗都要有可離線開啟的 HTML，並從[實驗首頁](../reports/html/index.html)點入。保留 Markdown 研究紀錄和原始結果以利追溯。首頁的「預留」代表尚無結果，「驗證中」代表已有部分分數，未完成盲測。

1. 新增編號目錄 `experiments/NN_name/`，提供 `run.py`、驗證步驟與 `report.py`。以 `python -B scripts/run_all.py NN_name` 執行。若有 `verify.py`，會在訓練後、產生報告前執行。此慣例也適用於原本預留的 07–10。
2. `report.py` 從已核對的資料產生 `reports/html/NN_name.html`，可沿用 `scripts/report_pages.py` 的表格與頁面函式。首頁按實驗目錄名稱排序，取頁面的 `<title>` 顯示名稱，自動加入返回連結。需自訂標題、摘要或沿用其他檔名時，登錄 `scripts/publish.py` 的 `ITEMS`。
3. 將只讀取既有預測的重建步驟及其前置檔登錄在 `scripts/generate_reports.py` 的 `REPORTS`。獨立流程結束時執行 `python -B scripts/publish.py`。只更新選定實驗時保留其他報告。
4. 用 `python -B scripts/generate_reports.py --plan` 查看本機能執行的步驟。去掉 `--plan` 會從既有預測和損失重算，含 12 的五批學習曲線、14 的現有驗證與 15 的分篇報告。14 依賴原本的 D 槽投影快取，重建不會啟動盲測。15 的完整紀錄保留原日期的研究快照。
5. 每個實驗結束都更新[研究主線與進度](../docs/experiment_log/研究主線與進度.md)的判讀日期、總覽、對應主線或方向、結果與來源、限制和下一步，並勾選已完成的待辦。新實驗從 17 起編號，16 已對應 `channel_blend`。如果測試仍在進行，保留未定狀態。
6. 更新判讀後執行 `python -B scripts/publish.py`。首頁發布時會依本機報告替換 MD 的 `<!-- reports:start -->` 至 `<!-- reports:end -->` 區塊，再從完整 MD 產生[研究進度 HTML](../reports/html/research-progress.html)。`run_all.py` 每個成功步驟也會自動同步，單純重建不會記為新一輪實驗。獨立程式完成後同樣要發布。保留兩個標記和五列主線總覽的順序。內文使用二、三級標題、段落、表格、單層清單、待辦、粗體、行內程式碼及相對連結。
7. 在 `cable-ml` 環境執行 `python -B -m unittest discover -s tests -p test_catalogue.py -v`，檢查進度同步、入口、返回連結、本機資源與部分內文數值。再於瀏覽器檢查新增頁面中的圖表和互動。

同一家族在不同訊噪比下仍歸入同一資料分割。七個訊噪比的合併成績包含同一批電纜的重複觀測，不能視為七倍的獨立電纜數。

## 第二階段的比較條件

- 維持原 600 筆電纜、導頻、標籤與家族切分。每個樣本的雜訊種子使用原值加上 `1000 × (SNR_dB − 20) / 5`，每一級跨 1,000，大於 600 筆樣本的種子跨度。重跑 20 dB 時核對原始通道。`noise_audit.mat` 僅供測試與作圖，不作為特徵。
- XGBoost 與 LightGBM 在原深度 4、學習率 0.1 外，加入較淺的 3 和步幅加倍的 0.2，檢驗較簡單的樹及較快更新的效果。128 個 PCA 分量各自在驗證集 RMSE 連續 50 輪未改善時停止。上限設為 2,000 以容納慢收斂分量。每個分量沿用各自的最佳輪數，再以完整複數阻抗的驗證 RMSE 選出結構參數。四個單執行緒工作程序分攤 128 個輸出。
- 隨機森林比較最大深度 10、14 和每葉最少 3、5 筆，涵蓋原值和限制較強的設定。保留 24、48 棵檢查點，再延伸至 100、200、400、600、800。以最低驗證誤差選模，若碰到上限則照實呈現。
- 以相同驗證與測試家族比較。樹模型與 LS-SVM 的搜尋預算、輸出維度不同。額外列出 LS-SVM 投影至 128 維的對照。樹模型的前後差異包含雜訊與調參兩項改動。
- `tests/pre_phase2_pooled.csv` 取自 85e2952 的 06_model_comparison 指標，每組對七個 RMSE 平方取平均再開根號。新報告使用此快照做描述性比較，不以舊測試結果選參。
