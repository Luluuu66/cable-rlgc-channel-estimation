XLPE 電纜 v2｜Bessel 解析式與 Riccati＋RK4 比較

執行方式
1. 在 MATLAB 將目前資料夾切換到本資料夾。
2. 在命令視窗執行：
   summary = run_v2_method_comparison;

這五個 .m 檔包含 v2 材料設定、兩種求解方法與繪圖程式。
程式用同一組材料與邊界條件，重算 1–30 MHz 共 1,857 個頻點。
已在 MATLAB R2026a 預發行版驗證，可單獨執行。

結果檔案
- v2_method_results/v2_comparison_padded.png
  R、L 的疊圖，以及內側、外側和總阻抗的相對差異。圖頂約 10% 留白。
- v2_method_results/v2_data.csv
  逐頻點列出兩法的 R、X、L，內側與外側複數阻抗的實部及虛部，
  各分量相對差異，以及總阻抗的絕對差異。可用 Excel 開啟。
  頻率欄為 Hz，L 為 H/m，阻抗及其絕對差異為 Ω/m，相對差異為比值。
- v2_method_results/v2_results.json
  兩法最大差異、發生頻率、RK4 收斂紀錄與各三次計時。名稱含
  inner_outer_total 的三欄依序為內側、外側、總阻抗，計時兩欄依序為 Bessel、RK4。

這份資料夾已附上一次 MATLAB 執行結果。重新執行會更新同名輸出。
Word 報告保留先前 v2 實驗的解釋及計時。新一輪計時會因電腦與負載而不同。
本比較驗證理想化分層模型內的數值一致性。電纜實物仍需量測校準。
沒有 Microsoft JhengHei 字型時，程式使用英文圖表標籤。
