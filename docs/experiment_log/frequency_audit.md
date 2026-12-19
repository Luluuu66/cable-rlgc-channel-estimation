# 健康 v2 頻點與資料對齊查核

本次要確認 RLGC 掃頻、OFDM 正頻導頻和回歸資料是否混用，並檢查申請書與程式是否一致。

**結論**　在本機已查核的程式與資料中，未發現三組頻率軸混用。原申請書「在 1 至 30 MHz 頻帶內取 928 個導頻點」容易低估發送端使用的導頻數，已修正。程式另補上讀檔檢查，避免兩份檔案同時偏移仍通過比對。未變更 MATLAB 生成方式、模型、資料切分、既有資料或實驗成績。

## 從掃頻到阻抗預測

| 用途 | 取點方法 | 結果 |
| --- | --- | --- |
| [健康 v2 掃頻](../../matlab/cable_parameters/run_health_baseline_comparison.m) | 在 1–30 MHz 每隔 625 Hz 計算 RLGC，含首尾 | 46,401 點 |
| [OFDM 導頻](../../matlab/ofdm/load_layered_v2_ofdm_parameters.m) | 64 MHz 取樣率除以 4,096，間距 15,625 Hz。從上表每隔 25 個間距取一點，零起算 bin 64 至 1920 | 1,857 點，含 30 MHz |
| [回歸資料](../../matlab/ofdm/run_healthy_v2_regression_600.m) | 32 個符號的 LS 平均完成後，通道估計和入口阻抗同取 bin `64:2:1918` | 928 點，間距 31,250 Hz，末點 29.96875 MHz |

從 1 MHz 起取 928 點，最後一點距起點有 927 個間距。若多取 bin 1920 會得到 929 點。若用 928 點將 1–30 MHz 兩端等分，也會改變中間各點的位置。模型的每個實部和虛部都對應同一頻率，因此 1,856 個實數代表 928 個複數值。

[批次 VMD](../../matlab/vmd/extract_vmd.m)採 4 個模態，每個模態取峰對峰值與中心頻率。原文獻講稿第 7 頁的 6 模態、12 特徵描述論文圖例，保留原文。四頻段統計是另一組 8 維特徵，由 928 點等分為四段，每段 232 點，取平均與標準差。

## 本機查核結果

| 檢查對象 | 結果 |
| --- | --- |
| RLGC 來源 | 現行與封存參考的 `v2_rlgc.csv` 內容相同，兩檔的 SHA-256 都符合 600 筆的 `validation.json`。另核對 OFDM 案例 A 與 v2 Bessel／RK4 比較表的 1,857 點。 |
| 健康資料 | 600、1,200、2,400、2,700、3,000、3,300、3,600 筆共七批。各批標籤及七種 SNR 的 49 個通道檔，頻率與矩陣形狀都正確。舊批次標籤逐值等於 3,600 筆對應的前段。兩批 30 筆試跑的頻率也相同。 |
| 泛化與配對 | 七種泛化條件的完整導頻與 MATLAB 列號均相符。實驗 13 和 15 各 690 筆，通道與標籤皆為 928 點。實驗 14 已有相同的頻率檢查，另核對 phase_transfer 的完整頻率和抽取結果。 |
| VMD | 案例 A 一組完整網格及四組抽取網格皆對齊。主批次、案例 A、七種 SNR、配對先導、實驗 14 的七份 VMD 檔及實驗 15，共 18 份設定均為 4 個模態。 |
| 既有模型輸出 | 實驗 01–06 有明列頻率軸的 12 份結果均相符。01–04 另核對 13 份含真值的結果，依樣本 ID 對回原標籤均一致。使用既有混合 SNR 的 `mix_E.npz` 預測及原標籤重算，RMSE 為 2.698368813865215 Ω。 |

**另以傳輸線公式重算。** 使用同一份 v2 RLGC，按 928 個實際頻率、各樣本線長及負載，計算傳輸線的 ABCD 參數，以 $Z_{in}=(AZ_L+B)/(CZ_L+D)$ 對照標籤。3,600 筆健康資料最大絕對差為 $1.985\times10^{-12}$ Ω，連同七種泛化條件及兩份配對資料，最大差為 $3.354\times10^{-12}$ Ω。600 筆無雜訊通道參照的最大絕對差為 $3.404\times10^{-14}$。這支持現有資料與模型的頻率對齊，無法由此驗證材料假設、實體電纜或老化辨識。

**查核界線。** 這次未重新訓練模型、重生全部帶雜訊波形、評分新保留資料或逐一還原未存頻率軸的預測。明確選用 `layered_v2` 才能重現健康 v2。單獨呼叫 `run_rlgc_ofdm_ls()` 預設為 `layered`，其導頻數相同但 RLGC 來源不同。主流程分別輸出兩版，沿用既有行為。

## 如何重新檢查

在已生成 MATLAB 主流程資料的專案根目錄，以 `cable-ml` 執行以下命令。第一行只讀檔案，檢查掃頻、導頻、輸出座標、形狀及 VMD 模態數。第二行執行測試，包含需本機結果的原有回歸測試。上面的傳輸線重算是本次另外做的內容核對。

```powershell
python -B scripts/audit_frequency.py
python -B -m unittest discover -s tests -v
```

只有程式時可用 `python -B -m unittest discover -s tests -p test_frequency.py -v`。四項測試涵蓋三組座標的關係、頻點偏移或錯序、多取末點、MATLAB 索引及版本資訊錯置。

## 本次專案修改清單

| 路徑 | 修改用途 |
| --- | --- |
| [README.md](../../README.md)、[matlab/ofdm/README.md](../../matlab/ofdm/README.md) | 分列三種頻率軸，補上如何指定健康 v2 及唯讀查核方法。 |
| [src/data/frequency.py](../../src/data/frequency.py)、[src/data/data_loader.py](../../src/data/data_loader.py) | 新增 v2 頻率定義，資料載入時核對實際座標、FFT bin 及生成紀錄。 |
| [experiments/11_generalization](../../experiments/11_generalization/) 內的 `run.py`、`coverage.py`、`physics.py`、`two_port.py`、`verify.py` | 核對完整導頻及 MATLAB 從 1 起算的列號。物理計算不再從單一對照檔推定所有案例的列號。 |
| [experiments/12_learning_curve](../../experiments/12_learning_curve/) 內的 `continue_curve.py`、`curve2400.py`、`curve3000.py`、`curve3600.py` | 先比對各批標籤的實際頻率，再沿用原本逐份核對通道檔的程序。 |
| [scripts/audit_frequency.py](../../scripts/audit_frequency.py)、[tests/test_frequency.py](../../tests/test_frequency.py) | 新增本機檔案查核工具與四項測試。 |
| 本機 `reports/proposal/` 內的 `C802_電纜研究提案範本`（Markdown、Word、PDF）、`提案閱讀版.html` | 說明先發送 1,857 點正頻導頻，通道估計後取出 928 點。 |
| 同資料夾的 `國科會大專學生研究計畫申請書_XLPE電纜阻抗估計` 與 `國科會大專學生研究計畫申請書_XLPE電纜阻抗估計_研究進度與未來規劃修訂版`（各含 Word、PDF） | 同步更正「導頻估計通道」段落。未動學校空白申請書。 |
| `docs/experiment_log/frequency_audit.md` | 本次查核依據、結論與修改紀錄。 |

三份 Word 在本機用 Microsoft Word 匯出為 PDF，以 Poppler 逐頁比對。頁數維持 4、7、8 頁，僅範本第 2 頁及兩份申請書第 3 頁的該段有差異。原始八個文件的本機備份在 `tmp/frequency_review/before/`。
