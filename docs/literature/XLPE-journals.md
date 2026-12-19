# XLPE 電纜通道估計與入口阻抗反演

目的是判斷在什麼條件下，含雜訊的 OFDM 通道頻率響應可以預測複數入口阻抗，以及這個預測能否為電纜異常偵測提供額外價值。

2026-12-13 整理。共 72 篇期刊，3 篇主軸、16 類先備知識共 47 篇、助理另查 22 篇。41 篇附 Xplore 文件頁。每一列最右欄都是我的全文補查問題，包含主軸與先備，不需要重複下載。

## 先讀與先取

1. [梁棟等，2019](https://ieeexplore.ieee.org/document/8746992/) 提出從 CFR 追蹤阻抗。先核對式 (16) 的輸出。若只估波動特徵或幅值，就不能把原文誤差直接拿來和你的複數 RMSE 排名。
2. 對讀 [系列二](https://epjournal.csee.org.cn/zh/article/doi/10.16543/j.2095-641x.electric.power.ict.2026.03.01/) 與 [系列一](https://epjournal.csee.org.cn/zh/article/doi/10.16543/j.2095-641x.electric.power.ict.2025.08.02/)。先釐清觀測量與阻抗標籤，再追溯異常如何改變傳輸線。系列二已在專案 references。
3. [Huo 等，2024](https://www.mdpi.com/1424-8220/24/2/335) 用健康狀態的量測訓練分群和 PCA，再看重建誤差。可用來設計直接從 CFR 偵測的對照組。人工引入的劣化與自然服役老化仍有差距。

若先從 IEEE 取一批，建議依序選先01、先20、先07、先10、先17、先05、先41、先42、先43。下表「首批」可直接篩選。我會先從公開來源處理主01、先02、主03、先47。主01 目前只看到索引中的正文片段，若方便取得 PDF 也值得一併保留。

## 優先回答的研究問題

- **通道是否足夠**　[專案紀錄](../experiment_log/05_impedance_regression_original.md) 以 928 點複數 H 反推同頻 Zin。對於 ABCD 二埠，若輸出電流定義為流入負載，Zin = (A·ZL+B)/(C·ZL+D)，H = ZL/[A·ZL+B+Zs(C·ZL+D)]。單頻 H 只限制分母的組合。若不限制二埠，僅憑這個式子無法唯一分離分子與分母。多頻資料加上電纜模型的限制仍可能足以預測。建議用先20檢視負載影響，再做未見線長與負載的留組測試。找出 H 差異低於量測噪聲而 Zin 相差大的配對。
- **誰提供額外資訊**　[最新實驗](../experiment_log/2026-12-12.md) 的混合訊噪比 LS-SVM 加分頻段統計為 2.7747 Ω。先固定同一切分比較 H、H 加頻段、H 加 VMD 及三者合併。分家族計算誤差差值，七個 SNR 的重複觀測要一起重抽。先28談分解，先31與先32用來檢查核回歸定義，先36至先38處理評估偏差。
- **反演對診斷的價值**　建議同時測 H、預測 Zin、直接量測或模擬真值 Zin 三條路徑。固定模型下預測 Zin 只是 H 的轉換，可能讓有限資料的分類器更好學，沒有增加感測資訊。以相同健康誤報率比較檢出率，另列負載改變、溫度漂移與真正劣化。參考主03、先41、先46。未有劣化樣本前只報健康反演。
- **硬體與資料**　[Benesl 等，2026](https://doi.org/10.1049/gtd2.70248) 的局放實驗有[作者公開資料](https://doi.org/10.5281/zenodo.15806637)。可先核對 SNR、吞吐量與調變欄位。未確認提供配對複數 Zin，不能預設可直接驗證回歸。先17可協助把傳播常數校準獨立於機器學習。
- **方法邊界**　先10至先15是內阻抗數值穩定與電磁場對照，未查得直接證實專案 Riccati／RK4 實作的期刊。先29來自振動訊號。先34與先35是樹方法基礎，沒有把 XGBoost、LightGBM 會議原作混入。先36的群組驗證概念來自其他領域。以上用途均需在電纜資料上驗證。

## 三個容易誤讀的地方

- [先20](https://ieeexplore.ieee.org/document/4408675/) 討論的是低壓地下配電網，適合借用負載、分支與線長的控制變因。中壓 XLPE 的數值仍需獨立校準。
- [先42](https://ieeexplore.ieee.org/document/4339488/) 以二埠法研究水樹劣化 XLPE 的複介電率。[先07](https://ieeexplore.ieee.org/document/1306725/) 處理半導電材料。建立水樹模型時，先把絕緣與半導電屏蔽分層，避免把兩層的損耗變化混在一起。
- [先43](https://ieeexplore.ieee.org/document/7179171/) 以寬頻阻抗譜推估局部劣化位置。要先核對其頻帶、轉換演算法及模擬條件，才能討論你的導頻能否支援同樣的解析度。全頻平均 RMSE 很低，仍可能抹掉局部反射特徵。

## 表格讀法

P1 優先釐清現有論述或下一次實驗，P2 完整方法和對照，P3 延伸。首批是其中最值得協助取得的 IEEE 文獻。查閱程度只表示本次接觸的內容。書目列是依題名與研究缺口安排的閱讀任務，不能引用為實驗結論。未確認權限的項目並不代表付費。

### 主軸

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 主01 P1 | [Real-Time Impedance Estimation for Power Line Communication](https://ieeexplore.ieee.org/document/8746992/) · [10.1109/access.2019.2925464](https://doi.org/10.1109/access.2019.2925464) | Dong Liang, Huashan Guo, Tao Zheng（2019）IEEE Access | 正文片段・公開來源可續查 | 從 CFR 估阻抗的直接前作。 | 對照式 (16) 前後的阻抗定義、幅相與誤差單位，判斷能否逐頻比較複數 RMSE。 |
| 主02 P1 | [基于电力线通信的电缆智能诊断(二)：信道及阻抗估计](https://epjournal.csee.org.cn/zh/article/doi/10.16543/j.2095-641x.electric.power.ict.2026.03.01/) · [10.16543/j.2095-641x.electric.power.ict.2026.03.01](https://doi.org/10.16543/j.2095-641x.electric.power.ict.2026.03.01) | 梁栋, 王梓伦, 刘虎 等（2026）电力信息与通信技术 | 摘要・本機有 PDF | 對照中文研究的 OFDM、通道及阻抗估計。 | 從本機 PDF 核對導頻間隔、平均方式、特徵及目標的維度，建立逐項重現表。 |
| 主03 P1 | [Validation of Machine Learning-Aided and Power Line Communication-Based Cable Monitoring Using Measurement Data](https://www.mdpi.com/1424-8220/24/2/335) · [10.3390/s24020335](https://doi.org/10.3390/s24020335) | Yinjia Huo, Kevin Wang, Lutz Lampe, Victor C.M. Leung（2024）Sensors | 正文片段・公開來源可續查 | 看健康模型如何用量測驗證異常。 | 摘錄電纜實體數、人工劣化方式和 PCA 重建誤差門檻，另建不經阻抗的對照組。 |

### 阻抗估計與量測

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先01 P1 首批1 | [Analysis of High-Frequency Impedance Measurement Techniques for Power Line Network Sensing](https://ieeexplore.ieee.org/document/7994720/) · [10.1109/jsen.2017.2732737](https://doi.org/10.1109/jsen.2017.2732737) | Federico Passerini, Andrea M. Tonello（2017）IEEE Sensors Journal | 摘要 | 分辨直接量阻抗與用通道預測。 | 整理各量測架構的已知量、參考面、噪聲傳遞，決定實測真值取得方法。 |
| 先02 P1 | [A novel fault monitoring method based on impedance estimation of power line communication equipment](https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2023.1103298/full) · [10.3389/fenrg.2023.1103298](https://doi.org/10.3389/fenrg.2023.1103298) | Dong Liang, Kaiwen Zhang, Song Ge, Yang Wang, Deyi Wang（2023）Frontiers in Energy Research | 正文片段・公開來源可續查 | 追蹤 CFR、VMD、決策樹到故障監測的流程。 | 查每個模態如何變成特徵、決策樹的標籤及故障判準，分離回歸和偵測誤差。 |
| 先03 P2 | [Accurate Impedance Measurement Technology for Power Line Communication Considering Noise Interference](https://doi.org/10.1049/rpg2.70028) · [10.1049/rpg2.70028](https://doi.org/10.1049/rpg2.70028) | Yu Zhou, Fan Gao, Yue Li, Zhen Zhang, Chao Zhou（2025）IET Renewable Power Generation | 書目 | 檢查含噪時阻抗量測本身的誤差。 | 查刺激信號與去噪前後的偏差，決定是否要對標籤加入量測誤差。 |

### 老化模型與 PLC

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先04 P1 | [基于电力线通信的电缆智能诊断(一)：含异常的高频信道传输模型](https://epjournal.csee.org.cn/zh/article/doi/10.16543/j.2095-641x.electric.power.ict.2025.08.02/) · [10.16543/j.2095-641x.electric.power.ict.2025.08.02](https://doi.org/10.16543/j.2095-641x.electric.power.ict.2025.08.02) | 梁栋, 刘虎, 王梓伦 等（2025）电力信息与通信技术 | 摘要 | 補齊中文系列的異常正向模型。 | 逐式核對老化區段的介電參數、長度及串接次序，整理可實作的異常情境。 |
| 先05 P1 首批6 | [Detection and Identification of Cable Aging Using Power Line Communication Technology](https://ieeexplore.ieee.org/document/10568213/) · [10.1109/tdei.2024.3417419](https://doi.org/10.1109/tdei.2024.3417419) | Dong Liang, Hu Liu, Yanting Wang, Kaiwen Zhang, Zilun Wang, Meijuan Luo, Tao Zheng, Chen Chi, A. M. Tonello（2024）IEEE Transactions on Dielectrics and Electrical Insulation | 摘要片段 | 比較水樹、電樹與熱老化的 PLC 診斷。 | 分開記錄各老化機制的參數來源、模擬及實測證據，決定第一批異常標籤。 |
| 先06 P2 | [Cable Diagnostics With Power Line Modems for Smart Grid Monitoring](https://ieeexplore.ieee.org/document/8704721/) · [10.1109/access.2019.2914580](https://doi.org/10.1109/access.2019.2914580) | Yinjia Huo, Gautham Prasad, Lazar Atanackovic, Lutz Lampe, Victor C. M. Leung（2019）IEEE Access | 摘要 | 看如何串接偵測、程度估計與定位。 | 核對反射特徵是否要額外量測，以及不同負載是否跨訓練測試重複。 |

### 分層材料與並聯導納

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先07 P1 首批3 | [Measurement technique for high frequency characterization of semi-conducting materials in extruded cables](https://ieeexplore.ieee.org/document/1306725/) · [10.1109/tdei.2004.1306725](https://doi.org/10.1109/tdei.2004.1306725) | G. Mugala, R. Eriksson, U. Gafvert, P. Pettersson（2004）IEEE Transactions on Dielectrics and Electrical Insulation | 正文片段 | 回查 v2 半導電材料的參數來源。 | 抄核複介電率頻散式、係數單位、試片與適用頻帶，標出 1–30 MHz 外插區。 |
| 先08 P2 | [Comparing two measurement techniques for high frequency characterization of power cable semiconducting and insulating materials](https://ieeexplore.ieee.org/document/1667728/) · [10.1109/tdei.2006.1667728](https://doi.org/10.1109/tdei.2006.1667728) | G. Mugala, R. Eriksson, P. Pettersson（2006）IEEE Transactions on Dielectrics and Electrical Insulation | 書目 | 理解兩種高頻材料測法的差別。 | 查樣本厚度、電極接觸和校正造成的差異，設定材料敏感度範圍。 |
| 先09 P1 | [Effects of Multiple Semiconducting Screens on Line Parameters and Wave Properties of Underground Cable](https://ieeexplore.ieee.org/document/8908768/) · [10.1109/access.2019.2955026](https://doi.org/10.1109/access.2019.2955026) | Swarnankur Ghosh, Mousam Ghosh, Supriyo Das（2019）IEEE Access | 書目 | 看多層半導電屏蔽如何影響線參數。 | 比對層界條件及串並聯等效式，檢查導電損失是否重複算入 G。 |

### 圓柱導體與數值穩定

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先10 P1 首批4 | [Highly Accurate and Numerically Stable Matrix Computations of the Internal Impedance of Multilayer Cylindrical Conductors](https://ieeexplore.ieee.org/document/8610320/) · [10.1109/temc.2018.2890447](https://doi.org/10.1109/temc.2018.2890447) | Krzysztof Kubiczek, Marian Kampik（2020）IEEE Transactions on Electromagnetic Compatibility | 書目 | 建立多層內阻抗的獨立計算基準。 | 比較矩陣正規化、層遞推和高頻極限，找出 Bessel 與 RK4 最容易分歧的條件。 |
| 先11 P2 | [High-Accurate Numerical Computation of Internal Impedance of Cylindrical Conductors for Complex Arguments of Arbitrary Magnitude](https://ieeexplore.ieee.org/document/6897971) · [10.1109/temc.2014.2352398](https://doi.org/10.1109/temc.2014.2352398) | Slavko Vujevic, Dino Lovric, Vedran Boras（2014）IEEE Transactions on Electromagnetic Compatibility | 書目 | 理解複數大引數造成的數值問題。 | 檢查函數比值、縮放及誤差基準，設計高導電率壓力測試。 |
| 先12 P3 | [Subconductor partition algorithm for the fast computation of cable impedance](https://doi.org/10.1016/j.epsr.2025.112391) · [10.1016/j.epsr.2025.112391](https://doi.org/10.1016/j.epsr.2025.112391) | Isaí Diaz, Felipe Uribe, Pavel Zuniga, Marcos Padilla, Juan Ramón Morales, Fernando Elizalde（2026）Electric Power Systems Research | 書目 | 用分割導體法交叉檢查串聯阻抗。 | 提取分割規則和收斂指標，指定數值參照的精度。 |

### 非同心幾何與電磁場

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先13 P2 | [Frequency-Dependent Coupled Field-Circuit Modeling of Armored Power Cables Using Finite Elements](https://ieeexplore.ieee.org/document/5754735/) · [10.1109/tmag.2010.2085036](https://doi.org/10.1109/tmag.2010.2085036) | Nagy Y. Abed, Osama A. Mohammed（2011）IEEE Transactions on Magnetics | 書目 | 學習有限元素與外電路耦合。 | 整理激勵、邊界、網格收斂及場量到阻抗的轉換，先以同心結構校準再改偏心。 |
| 先14 P2 | [Calculation of Multiconductor Underground Cables High-Frequency Per-Unit-Length Parameters Using Electromagnetic Modal Analysis](https://ieeexplore.ieee.org/document/6362251/) · [10.1109/tpwrd.2012.2224382](https://doi.org/10.1109/tpwrd.2012.2224382) | Shahnoor Habib, Behzad Kordi（2013）IEEE Transactions on Power Delivery | 書目 | 比較高頻多導體每單位長度參數。 | 確認導體電流方向與回流路徑，判斷單模近似的限制。 |
| 先15 P2 | [MoM-SO: A Complete Method for Computing the Impedance of Cable Systems Including Skin, Proximity, and Ground Return Effects](https://ieeexplore.ieee.org/document/6975222/) · [10.1109/tpwrd.2014.2378594](https://doi.org/10.1109/tpwrd.2014.2378594) | Utkarsh R. Patel, Piero Triverio（2015）IEEE Transactions on Power Delivery | 書目 | 評估集膚、鄰近及大地回流。 | 找出大地回流和鄰近效應可忽略的幾何及頻率條件，界定 2D 模型。 |

### 線參數與傳播量測

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先16 P2 | [Dependence of XLPE insulated power cable wave propagation characteristics on design parameters](https://ieeexplore.ieee.org/document/4150607/) · [10.1109/tdei.2007.344619](https://doi.org/10.1109/tdei.2007.344619) | Gavita Mugala, Roland Eriksson, Per Pettersson（2007）IEEE Transactions on Dielectrics and Electrical Insulation | 書目 | 找出幾何設計如何改變傳播。 | 核對尺寸、公差和衰減關係，改進健康家族抽樣。 |
| 先17 P1 首批5 | [Extraction of Propagation Constant of XLPE Cable Using Time-Domain Transmission](https://ieeexplore.ieee.org/document/6823754/) · [10.1109/tim.2014.2324811](https://doi.org/10.1109/tim.2014.2324811) | Dong Sik Shin, Hyeon Dong Cho, Wee Sang Park, Sang-Hwa Yi, Jong-Ho Sun（2014）IEEE Transactions on Instrumentation and Measurement | 書目 | 從 XLPE 時域穿透量測取得傳播常數。 | 查線長、反射處理、相位解纏和有效頻帶，規劃獨立驗證衰減與相位。 |
| 先18 P2 | [Power Line Communication in Medium Voltage Systems: Characterization of MV Cables](https://ieeexplore.ieee.org/document/4480134/) · [10.1109/tpwrd.2008.919048](https://doi.org/10.1109/tpwrd.2008.919048) | A. Cataliotti, A. Daidone, G. Tine（2008）IEEE Transactions on Power Delivery | 書目 | 將中壓電纜特性連到 PLC 頻帶。 | 比對護層接地、量測埠和型號，挑選與模擬相近的曲線。 |

### 傳輸線與負載

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先19 P2 | [A Medium-Voltage Cables Model for Power-Line Communication](https://ieeexplore.ieee.org/document/4711079/) · [10.1109/tpwrd.2008.2002664](https://doi.org/10.1109/tpwrd.2008.2002664) | A. Cataliotti, A. Daidone, G. Tine（2009）IEEE Transactions on Power Delivery | 書目 | 對照中壓電纜的通道模型。 | 查訊源分壓與終端條件，統一 Vload/Vs 和其他通道定義。 |
| 先20 P1 首批2 | [The Influence of Load Impedance, Line Length, and Branches on Underground Cable Power-Line Communications (PLC) Systems](https://ieeexplore.ieee.org/document/4408675/) · [10.1109/tpwrd.2007.911020](https://doi.org/10.1109/tpwrd.2007.911020) | Justinian Anatory, Nelson Theethayi, Rajeev Thottappillil, M. M Kissaka, N. H. Mvungi（2008）IEEE Transactions on Power Delivery | 摘要片段 | 理解負載、長度和分支如何混淆反演。 | 列出負載與長度掃描條件，設計 H 接近但 Zin 不同的樣本配對。 |
| 先21 P2 | [A multipath model for the powerline channel](https://ieeexplore.ieee.org/document/996069/) · [10.1109/26.996069](https://doi.org/10.1109/26.996069) | M. Zimmermann, K. Dostert（2002）IEEE Transactions on Communications | 書目 | 理解多重反射的頻域凹谷。 | 對照路徑延遲和衰減項，解釋分頻段特徵在何處失效。 |

### OFDM 導頻與同步

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先22 P1 | [Channel estimation techniques based on pilot arrangement in OFDM systems](https://ieeexplore.ieee.org/document/1033876/) · [10.1109/tbc.2002.804034](https://doi.org/10.1109/tbc.2002.804034) | S. Coleri, M. Ergen, A. Puri, A. Bahai（2002）IEEE Transactions on Broadcasting | 書目 | 理解導頻配置、LS 和插值。 | 比較導頻上估計與全頻插值的誤差定義，核對目前 928 點的比較範圍。 |
| 先23 P2 | [Robust frequency and timing synchronization for OFDM](https://ieeexplore.ieee.org/document/650240/) · [10.1109/26.650240](https://doi.org/10.1109/26.650240) | T.M. Schmidl, D.C. Cox（1997）IEEE Transactions on Communications | 書目 | 補上收發端時間與頻率同步。 | 提取前導結構與殘差模型，測試相位旋轉對複數回歸的影響。 |
| 先24 P2 | [Performance of Underground Cables That Use OFDM Systems for Broadband Power-Line Communications](https://ieeexplore.ieee.org/document/5235761/) · [10.1109/tpwrd.2009.2031674](https://doi.org/10.1109/tpwrd.2009.2031674) | Justinian Anatory, Nelson Theethayi, Rajeev Thottappillil（2009）IEEE Transactions on Power Delivery | 書目 | 把 OFDM 假設放回地下電纜。 | 比較衰減、延遲展寬與保護間隔，檢查目前接收端的理想化條件。 |

### PLC 雜訊

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先25 P1 | [Analysis and modeling of impulsive noise in broad-band powerline communications](https://ieeexplore.ieee.org/document/990732/) · [10.1109/15.990732](https://doi.org/10.1109/15.990732) | M. Zimmermann, K. Dostert（2002）IEEE Transactions on Electromagnetic Compatibility | 書目 | 建立脈衝噪聲基準。 | 整理幅度、持續時間及到達間隔的量測範圍，避免直接移植不同電網參數。 |
| 先26 P2 | [Performance Analysis of OFDM Systems for Broadband Power Line Communications Under Impulsive Noise and Multipath Effects](https://ieeexplore.ieee.org/document/1413302/) · [10.1109/tpwrd.2005.844320](https://doi.org/10.1109/tpwrd.2005.844320) | Y.H. Ma, P.L. So, E. Gunawan（2005）IEEE Transactions on Power Delivery | 書目 | 理解多徑與突發噪聲的聯合作用。 | 查固定平均功率時受干擾子載波的變化，設計等 SNR 對照。 |
| 先27 P2 | [Statistical Modeling of Periodic Impulsive Noise in Indoor Power-Line Channels](https://ieeexplore.ieee.org/document/6178299/) · [10.1109/tpwrd.2012.2188910](https://doi.org/10.1109/tpwrd.2012.2188910) | Fabio Gianaroli, Fabrizio Pancaldi, Enrico Sironi, Marco Vigilante, Giorgio Matteo Vitetta, Alessandro Barbieri（2012）IEEE Transactions on Power Delivery | 書目 | 檢查週期性雜訊。 | 核對與電網週期的關係，測試 32 符號平均對相關雜訊的效果。 |

### VMD 與 PCA

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先28 P1 | [Variational Mode Decomposition](https://ieeexplore.ieee.org/document/6655981/) · [10.1109/tsp.2013.2288675](https://doi.org/10.1109/tsp.2013.2288675) | Konstantin Dragomiretskiy, Dominique Zosso（2014）IEEE Transactions on Signal Processing | 書目 | 理解變分分解、中心頻率與停止條件。 | 核對輸入軸、邊界延拓、模態數及收斂準則，區分頻譜上的振盪與物理頻率。 |
| 先29 P2 | [An Automatic Parameter Setting Variational Mode Decomposition Method for Vibration Signals](https://ieeexplore.ieee.org/document/10151691/) · [10.1109/tii.2023.3285030](https://doi.org/10.1109/tii.2023.3285030) | Aina Wang, Pan Qin, Xi-Ming Sun, Yingshun Li（2024）IEEE Transactions on Industrial Informatics | 書目 | 研究 VMD 調參的可重現性。 | 找出參數選擇準則能否轉到頻率序列，僅在訓練家族選參。 |
| 先30 P2 | [Principal component analysis: a review and recent developments](https://doi.org/10.1098/rsta.2015.0202) · [10.1098/rsta.2015.0202](https://doi.org/10.1098/rsta.2015.0202) | Ian T. Jolliffe, Jorge Cadima（2016）Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences | 書目 | 分辨 PCA 降維和重建偵測。 | 比較中心化、標準化、保留變異與預測能力，設計相同維度的消融。 |

### 核回歸與多輸出

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先31 P1 | [Multi-output least-squares support vector regression machines](https://doi.org/10.1016/j.patrec.2013.01.015) · [10.1016/j.patrec.2013.01.015](https://doi.org/10.1016/j.patrec.2013.01.015) | Shuo Xu, Xin An, Xiaodong Qiao, Lijun Zhu, Lin Li（2013）Pattern Recognition Letters | 書目 | 對照多輸出 LS-SVR 的數學定義。 | 比對目標函數、輸出耦合及截距，確認共用核矩陣是否等價。 |
| 先32 P1 | [Fast cross-validation algorithms for least squares support vector machine and kernel ridge regression](https://doi.org/10.1016/j.patcog.2006.12.015) · [10.1016/j.patcog.2006.12.015](https://doi.org/10.1016/j.patcog.2006.12.015) | Senjian An, Wanquan Liu, Svetha Venkatesh（2007）Pattern Recognition | 書目 | 釐清 LS-SVM 和核 Ridge 的關係。 | 逐式比對正則化尺度、偏置與驗證公式，避免把等價模型當成兩個獨立基準。 |
| 先33 P2 | [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634) · [10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634) | Arthur E. Hoerl, Robert W. Kennard（1970）Technometrics | 書目 | 建立線性 Ridge 基準。 | 查尺度與收縮如何改變估計，對照複數拆分及多輸出損失。 |

### 樹模型比較

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先34 P2 | [Random Forests](https://doi.org/10.1023/a:1010933404324) · [10.1023/a:1010933404324](https://doi.org/10.1023/a:1010933404324) | Leo Breiman（2001）Machine Learning | 書目 | 理解隨機森林的特徵抽樣。 | 檢查袋外誤差能否隔離家族，優先以共同家族測試集比較。 |
| 先35 P2 | [Greedy function approximation: A gradient boosting machine.](https://doi.org/10.1214/aos/1013203451) · [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451) | Jerome H. Friedman（2001）The Annals of Statistics | 書目 | 理解梯度提升的損失與殘差。 | 對照每個頻點單獨擬合和整體損失，解釋 XGBoost 與 LightGBM 比較限制。 |

### 評估與資料洩漏

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先36 P1 | [Cross‐validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881) · [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881) | David R. Roberts, Volker Bahn, Simone Ciuti, Mark S. Boyce, Jane Elith, Gurutzeta Guillera‐Arroita, Severin Hauenstein, José J. Lahoz‐Monfort, Boris Schröder, Wilfried Thuiller, David I. Warton, Brendan A. Wintle, Florian Hartig, Carsten F. Dormann（2017）Ecography | 書目 | 為家族切分建立方法依據。 | 用同一家族兩筆和七種 SNR 的群組關係決定外層切分及重抽樣單位。 |
| 先37 P2 | [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804) · [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) | Sayash Kapoor, Arvind Narayanan（2023）Patterns | 書目 | 排查資料洩漏。 | 檢查 PCA、標準化、超參數和測試集重用，建立資料流程稽核表。 |
| 先38 P2 | [Bias in error estimation when using cross-validation for model selection](https://doi.org/10.1186/1471-2105-7-91) · [10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91) | Sudhir Varma, Richard Simon（2006）BMC Bioinformatics | 書目 | 控制選模偏差。 | 對照內外層驗證，區分挑出最佳組合與估計泛化誤差。 |

### 異常偵測與定位

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先39 P2 | [Smart Grid Monitoring Using Power Line Modems: Effect of Anomalies on Signal Propagation](https://ieeexplore.ieee.org/document/8653266/) · [10.1109/access.2019.2901861](https://doi.org/10.1109/access.2019.2901861) | Federico Passerini, Andrea M. Tonello（2019）IEEE Access | 書目 | 先讀異常對訊號傳播的作用。 | 比較線路、負載與拓撲變化的觀測特徵，設計健康負對照。 |
| 先40 P2 | [Smart Grid Monitoring Using Power Line Modems: Anomaly Detection and Localization](https://ieeexplore.ieee.org/document/8641473/) · [10.1109/tsg.2019.2899264](https://doi.org/10.1109/tsg.2019.2899264) | Federico Passerini, Andrea M. Tonello（2019）IEEE Transactions on Smart Grid | 書目 | 再讀如何判斷及定位異常。 | 抽取需要的量測埠、歷史基準和定位誤差，判斷單一通道能做哪一步。 |
| 先41 P1 首批7 | [Condition Monitoring of Underground Power Cables Via Power-Line Modems and Anomaly Detection](https://ieeexplore.ieee.org/document/10304371/) · [10.1109/tpwrd.2023.3322380](https://doi.org/10.1109/tpwrd.2023.3322380) | Mojtaba Yeganejou, Tessa Ryan, Mohammadhossein Reshadi, Scott Dick, Michael G Lipsett（2024）IEEE Transactions on Power Delivery | 摘要片段 | 針對地下電纜絕緣過熱設計驗證。 | 核對熱損傷形成方式、電纜數、測次與誤報，區別暫態升溫和永久劣化。 |

### 介電劣化與阻抗頻譜

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先42 P1 首批8 | [High Frequency Characteristics of Water-Tree Degraded XLPE Insulation in Power Cables](https://ieeexplore.ieee.org/document/4339488/) · [10.1109/tdei.2007.4339488](https://doi.org/10.1109/tdei.2007.4339488) | Gavita Mugala, Roland Eriksson, Per Pettersson（2007）IEEE Transactions on Dielectrics and Electrical Insulation | 摘要片段 | 找高頻水樹劣化的材料依據。 | 查健康與劣化試片在重疊頻帶的差異及不確定度，決定是否可注入模型。 |
| 先43 P1 首批9 | [Local degradation diagnosis for cable insulation based on broadband impedance spectroscopy](https://ieeexplore.ieee.org/document/7179171/) · [10.1109/tdei.2015.004799](https://doi.org/10.1109/tdei.2015.004799) | Zhiqiang Zhou, Dandan Zhang, Junjia He, Menghu Li（2015）IEEE Transactions on Dielectrics and Electrical Insulation | 摘要片段 | 比較實測寬頻阻抗與局部劣化。 | 核對缺陷長度、嚴重度、終端和頻率解析度，找出反演必須保留的微小變化。 |
| 先44 P2 | [Model-Based Location of Segmental Aging for Underground Power Cables in Distribution Grids](https://ieeexplore.ieee.org/document/10375987) · [10.17775/cseejpes.2022.01310](https://doi.org/10.17775/cseejpes.2022.01310) | Y. Wu, Y. Yang, P. Zhang（2026）CSEE Journal of Power and Energy Systems | 書目 | 理解分段老化定位的限制。 | 查需要哪些已知線參數、定位盲區與多段情境，規劃後續分段模型。 |

### 實測與混淆因素

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 先45 P2 | [Channel Model and Measurement Methods for 10-kV Medium-Voltage Power Lines](https://ieeexplore.ieee.org/document/4039494/) · [10.1109/tpwrd.2006.876697](https://doi.org/10.1109/tpwrd.2006.876697) | Yang Xiaoxian, Zheng Tao, Zhang Baohui, Huang Zonghong, Chen Jian, Gui Zhiqiang（2007）IEEE Transactions on Power Delivery | 書目 | 參考 10 kV 中壓量測方法。 | 先判斷架空線或電纜及接線方式，再選擇可移植的校準步驟。 |
| 先46 P1 | [Analysis and verification of signal propagation as method for temperature monitoring of underground power cables](https://doi.org/10.1016/j.epsr.2022.108739) · [10.1016/j.epsr.2022.108739](https://doi.org/10.1016/j.epsr.2022.108739) | Peter Wouters, Armand van Deursen, Yan Li（2022）Electric Power Systems Research | 書目 | 分離溫度引起的正常傳播漂移。 | 找可逆溫變造成的相位和速度偏差，加入健康測試條件。 |
| 先47 P2 | [Power Line Communication as a Sensor: Medium Voltage Cable Diagnostics](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/gtd2.70248) · [10.1049/gtd2.70248](https://doi.org/10.1049/gtd2.70248) | Lukas Benesl, Petr Mlynek, Michal Krbal, Martin Rusz, Petr Musil, Jiri Misurec, Jan Slacik（2026）IET Generation, Transmission & Distribution | 正文片段・公開來源可續查 | 看局部放電如何影響寬頻 PLC 指標。 | 核對資料欄位與耦合器，判斷可否用於外部異常驗證，先確認是否含阻抗真值。 |

### 助理補查

| 編號與順位 | 論文與連結 | 作者及期刊 | 查閱 | 研究用途 | 助理要從全文核對什麼 |
|---|---|---|---|---|---|
| 補01 P2 | [A generalized approach to deduce the impedance and admittance of underground cable containing N semiconductor screens](https://doi.org/10.1016/j.jestch.2021.06.009) · [10.1016/j.jestch.2021.06.009](https://doi.org/10.1016/j.jestch.2021.06.009) | Swarnankur Ghosh, Supriyo Das（2022）Engineering Science and Technology, an International Journal | 書目 | 多層導納公式的第二來源。 | 逐層比較 N 層屏蔽的化簡式與極限，驗證厚度趨零時的結果。 |
| 補02 P2 | [Characteristic Impedance Analysis of Medium-Voltage Underground Cables with Grounded Shields and Armors for Power Line Communication](https://doi.org/10.3390/electronics8050571) · [10.3390/electronics8050571](https://doi.org/10.3390/electronics8050571) | Hongshan Zhao, Weitao Zhang, Yan Wang（2019）Electronics | 書目 | 護層接地對特性阻抗的影響。 | 確認 Zc 的模態定義和接地條件，避免拿它充當 Zin 標籤。 |
| 補03 P2 | [Estimation of multi‐conductor powerline cable parameters for the modelling of transfer characteristics](https://doi.org/10.1049/iet-smt.2012.0123) · [10.1049/iet-smt.2012.0123](https://doi.org/10.1049/iet-smt.2012.0123) | Linyu Wang, Gustavo Avolio, Geert Deconinck, Emmanuel Van Lil, Loi Lei Lai（2014）IET Science, Measurement & Technology | 書目 | 參數辨識需要多少觀測。 | 記錄估計哪些參數、哪些量需預先已知及解的限制，建立可辨識性清單。 |
| 補04 P3 | [Impedance modeling of low-voltage cables considering capacitances and parameter uncertainty using finite-element method](https://doi.org/10.1016/j.epsr.2024.110794) · [10.1016/j.epsr.2024.110794](https://doi.org/10.1016/j.epsr.2024.110794) | Max Murglat, Andreas Ulbig, Simon Krahl（2024）Electric Power Systems Research | 書目 | 線參數的聯合不確定度。 | 比較電容及尺寸誤差如何傳遞到阻抗，決定健康範圍要不要做相關抽樣。 |
| 補05 P2 | [Effect of Cable Load Impedance on Coupling Schemes for MV Power Line Communication](https://ieeexplore.ieee.org/document/1413297/) · [10.1109/tpwrd.2005.844334](https://doi.org/10.1109/tpwrd.2005.844334) | P.A.A.F. Wouters, P.C.J.M. vanderWielen, J. Veen, P. Wagenaars, E.F. Steennis（2005）IEEE Transactions on Power Delivery | 書目 | 量測耦合和終端交互作用。 | 抽取耦合器等效電路和負載變動時的增益，估算去嵌入需求。 |
| 補06 P3 | [Power line communication: A review on couplers and channel characterization](https://doi.org/10.3934/electreng.2022016) · [10.3934/electreng.2022016](https://doi.org/10.3934/electreng.2022016) | Martial Giraneza, Khaled Abo-Al-Ez（2022）AIMS Electronics and Electrical Engineering | 書目 | 補查耦合與通道量測架構。 | 比較電容耦合和電感耦合的頻帶、校正及限制，列出儀器規格需求。 |
| 補07 P3 | [Narrowband power line communication: Medium voltage cable modeling and laboratory experimental results](https://doi.org/10.1016/j.epsr.2013.04.009) · [10.1016/j.epsr.2013.04.009](https://doi.org/10.1016/j.epsr.2013.04.009) | Theofilos A. Papadopoulos, Andreas I. Chrysochos, Grigoris K. Papagiannis（2013）Electric Power Systems Research | 書目 | 窄頻中壓實驗可移植性。 | 核對實驗拓撲、模型對實測的誤差，不移植窄頻的數值係數。 |
| 補08 P3 | [ML estimation of time and frequency offset in OFDM systems](https://ieeexplore.ieee.org/document/599949/) · [10.1109/78.599949](https://doi.org/10.1109/78.599949) | J.J. van de Beek, M. Sandell, P.O. Borjesson（1997）IEEE Transactions on Signal Processing | 書目 | 另一種 OFDM 同步基準。 | 檢查循環字首帶來的估計資訊與假設，設計同步殘差測試。 |
| 補09 P2 | [Modeling and Analysis of Noise Effects on Broadband Power-Line Communications](https://ieeexplore.ieee.org/document/1413296/) · [10.1109/tpwrd.2005.844349](https://doi.org/10.1109/tpwrd.2005.844349) | H. Meng, Y.L. Guan, S. Chen（2005）IEEE Transactions on Power Delivery | 書目 | 寬頻噪聲的頻譜形狀。 | 摘錄功率譜和量測位置，用以測試有色及白噪聲下的排名。 |
| 補10 P3 | [Impulsive noise estimation and suppression in OFDM systems over in‐home power line channels](https://doi.org/10.1002/dac.2831) · [10.1002/dac.2831](https://doi.org/10.1002/dac.2831) | Mohammad Reza Ahadiat, Paeiz Azmi, Afrooz Haghbin（2014）International Journal of Communication Systems | 書目 | 脈衝噪聲抑制的副作用。 | 檢查接收端抑制是否改變導頻相位，以阻抗誤差重評。 |
| 補11 P3 | [Weighted least squares support vector machines: robustness and sparse approximation](https://doi.org/10.1016/s0925-2312(01)00644-0) · [10.1016/s0925-2312(01)00644-0](https://doi.org/10.1016/s0925-2312(01)00644-0) | J.A.K. Suykens, J. De Brabanter, L. Lukas, J. Vandewalle（2002）Neurocomputing | 書目 | 低 SNR 樣本如何加權。 | 比較權重依據和穩健損失，排除推論時拿不到的權重資訊。 |
| 補12 P2 | [A new dielectric response model for water tree degraded XLPE insulation - part a: model development with small sample verification](https://ieeexplore.ieee.org/document/4591236/) · [10.1109/tdei.2008.4591236](https://doi.org/10.1109/tdei.2008.4591236) | A.J. Thomas, T.K. Saha（2008）IEEE Transactions on Dielectrics and Electrical Insulation | 書目 | 水樹介電模型的構成。 | 摘錄等效結構、頻率和電壓依賴，標示與 MHz 線性模型衝突的假設。 |
| 補13 P2 | [A new dielectric response model for water tree degraded XLPE insulation - part b: dielectric response interpretation](https://ieeexplore.ieee.org/document/4591237/) · [10.1109/tdei.2008.4591237](https://doi.org/10.1109/tdei.2008.4591237) | A. Thomas, T. Saha（2008）IEEE Transactions on Dielectrics and Electrical Insulation | 書目 | 水樹介電模型的解釋。 | 回查參數擬合的實驗範圍與非唯一性，限制模型可聲稱的物理意義。 |
| 補14 P2 | [Locating Method for Electrical Tree Degradation in XLPE Cable Insulation Based on Broadband Impedance Spectrum](https://doi.org/10.3390/polym14183785) · [10.3390/polym14183785](https://doi.org/10.3390/polym14183785) | Tao Han, Yufei Yao, Qiang Li, Youcong Huang, Zhongnan Zheng, Yu Gao（2022）Polymers | 書目 | 電樹位置與反射特徵。 | 整理缺陷樣本、頻寬和距離解析度，判定是否能從現有頻點辨識。 |
| 補15 P2 | [Improved Locating Method for Local Defects in XLPE Cable Based on Broadband Impedance Spectrum](https://doi.org/10.3390/en15218295) · [10.3390/en15218295](https://doi.org/10.3390/en15218295) | Liqiang Wei, Xianhai Pang, Jingang Su, Tao Han, Yufei Yao（2022）Energies | 書目 | 比較阻抗定位演算法。 | 檢查窗函數與端點反射造成的假峰，設計定位基準。 |
| 補16 P2 | [Fault detection and location in power distribution systems: The usefulness of the HS-OFDM scheme for time-domain reflectometry](https://doi.org/10.1016/j.epsr.2021.107600) · [10.1016/j.epsr.2021.107600](https://doi.org/10.1016/j.epsr.2021.107600) | Lucas Giroto de Oliveira, Mateus de L. Filomeno, H. Vincent Poor, Moisés V. Ribeiro（2022）Electric Power Systems Research | 書目 | OFDM 反射法能否提供獨立資訊。 | 核對發收架構與方向性，確認是否必須增加單端反射量測。 |
| 補17 P3 | [Online detection and assessment of cable insulation fault based on time–frequency domain reflectometry](https://doi.org/10.1063/5.0191802) · [10.1063/5.0191802](https://doi.org/10.1063/5.0191802) | Zhendong Yin, Hongzhen Chen, Li Wang（2024）AIP Advances | 書目 | 時頻反射的額外代價。 | 比較注入波形、分類依據與硬體需求，決定是否納入延伸實驗。 |
| 補18 P2 | [Cable Monitoring Using Broadband Power Line Communication](https://doi.org/10.3390/s22083019) · [10.3390/s22083019](https://doi.org/10.3390/s22083019) | Lukas Benesl, Petr Mlynek, Michal Ptacek, Vaclav Vycital, Jiri Misurec, Jan Slacik, Martin Rusz, Petr Musil（2022）Sensors | 書目 | 用通訊設備做連續監測。 | 找出設備可匯出的原始通道欄位、採樣週期及可追蹤指標。 |
| 補19 P2 | [Temperature dependent signal propagation velocity: possible indicator for mv cable dynamic rating](https://ieeexplore.ieee.org/document/7076761/) · [10.1109/tdei.2015.7076761](https://doi.org/10.1109/tdei.2015.7076761) | Yan Li, Peter A. A. F. Wouters, Paul Wagenaars, Peter C. J. M. van der Wielen, E. Fred Steennis（2015）IEEE Transactions on Dielectrics and Electrical Insulation | 書目 | 溫度對傳播速度的影響。 | 查係數隨頻率與線型的變化，決定不同溫度是否需要重新校準。 |
| 補20 P3 | [Wave‐Velocity‐Based Temperature Monitoring Applied to Underground Power Cables in Medium‐Voltage Networks—Discrimination of Individual Cable Temperatures in a Distribution Grid](https://doi.org/10.1049/hve2.70211) · [10.1049/hve2.70211](https://doi.org/10.1049/hve2.70211) | Peter Wouters, Peter van der Wielen, Yan Li（2026）High Voltage | 書目 | 多條線的溫度可分辨性。 | 核對混合路徑和不同線段的分離條件，檢查多段異常的混淆。 |
| 補21 P2 | [Edge Network Sensing of Cable Insulation Aging Using High-Frequency Power Flow Analysis of PLC Signals](https://ieeexplore.ieee.org/document/11479673/) · [10.1109/jsen.2026.3681026](https://doi.org/10.1109/jsen.2026.3681026) | Dong Liang, Tengzhuo Zhao, Yanting Wang, Yihua Zhang, Chi Chen, Tao Zheng, Andrea M. Tonello（2026）IEEE Sensors Journal | 摘要片段 | 近期用高頻功率流做老化感測。 | 確認需要電流、電壓或方向性資訊的程度，判斷能否與只用 H 的方法公平比較。 |
| 補22 P3 | [A Novel Health Index for MV Cable Joint Aging Prediction Based on Dynamic Graph Attention Model](https://ieeexplore.ieee.org/document/10924285/) · [10.1109/tim.2025.3550602](https://doi.org/10.1109/tim.2025.3550602) | Virginia Negri, Alessandro Mingotti, Roberto Tinarelli, Lorenzo Peretto, Lala Shakti Swarup Ray, Bo Zhou, Paul Lukowicz（2025）IEEE Transactions on Instrumentation and Measurement | 書目 | 接頭與電纜本體分開標記。 | 核對健康指數的標註來源與時間切分，避免直接把接頭風險當成絕緣老化。 |

## 檢索與限制

AI 輔助檢索，採目的性篩選。查詢 Crossref 公開作品索引、IEEE Xplore 可見索引與出版社頁面，並沿中文系列、Liang、Huo、Passerini、Mugala 等作者及相關引文延伸。以下列出可重跑的核心搜尋式，英文詞組可用空格或 AND 串接。

- 基于电力线通信的电缆智能诊断、信道及阻抗估计、含异常的高频信道传输模型
- power line communication + CFR + impedance estimation + Liang / VMD / LS-SVM
- power line modem + cable diagnostics + measurement / insulation overheating / anomaly detection
- XLPE + semiconducting screens + propagation constant / high frequency / water tree / temperature
- multilayer cylindrical conductor + internal impedance + Bessel / Riccati / finite element
- medium voltage cable + load impedance + coupling / branches / transfer function
- OFDM + pilot arrangement / synchronization / impulsive noise + power line
- multi-output least squares support vector regression / kernel ridge / hierarchical cross validation / leakage
- broadband impedance spectroscopy + local degradation / segmental aging / electrical tree

Crossref 批次查詢使用 journal-article 篩選，再依刊名複查。排除會議、論文集、只有預印本及無法確認的記錄。以 DOI 和題名去重。中文系列採期刊官網，其餘核對 Crossref 書目。出版年按卷期或登錄日期，可能與 Early Access 年份不同。未逐篇登入 Xplore 或下載全文，部分查詢失敗後換用題名及 DOI 搜尋。未完整遍歷付費索引、引文網絡或撤稿資料庫，不能保證窮盡。