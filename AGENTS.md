# 實驗報告

本專案每個實驗結束時都要產生繁體中文 HTML 報告，並更新 `reports/html/index.html`。保留原有實驗與研究紀錄。新實驗遵循 [實驗報告流程](experiments/README.md#新增與驗證報告)，將產生 HTML 與更新首頁納入執行流程。

- 先由原始預測或損失核對指標、圖表和內文。說明研究目的、條件、樣本與切分、主要結果、限制及資料來源。明確區分驗證、測試和探索性比較。
- 預留項目與進行中結果如實標記。報告重建只使用已完成的輸出，勿藉此啟動另行管控的盲測。
- 每完成一個實驗（含獨立流程），同步更新 [研究主線與進度](docs/experiment_log/研究主線與進度.md) 的研究判讀日期、對應主線或方向、總覽、可追溯結果、限制與下一步，並核對待辦勾選。負結果也要記錄。保留文末 `reports:start` 和 `reports:end` 自動區塊，不手改生成的 HTML。
- 完成上述更新後執行 `python -B scripts/publish.py`，讓首頁、MD 的發布進度與 `reports/html/research-progress.html` 一起更新。確認新實驗已列入兩份進度文件，判讀與驗證狀態一致。
- 完成後確認能從首頁進入、返回、離線檢視，執行 `python -B -m unittest discover -s tests -p test_catalogue.py -v`。交付時附上首頁連結。
