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
| compare | 06_model_comparison | 比較樹模型與 LS-SVM 的測試結果，發布六份報告與索引。 |

07_deep_learning、08_fault_detection、09_multitask_learning、10_physics_informed 和 11_generalization 預留給深度學習、故障偵測、多任務學習、物理約束與泛化驗證。這些目錄尚無可重跑的實驗。

同一家族在不同訊噪比下仍歸入同一資料分割。七個訊噪比的合併成績包含同一批電纜的重複觀測，不能視為七倍的獨立電纜數。
