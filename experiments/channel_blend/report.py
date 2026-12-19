"""Write an offline interactive table and a research summary from audited files."""
import csv
import json
import design as d

LABEL=dict(E="原版 LS-SVM",P="相位補償",H2="H² 回歸",M="自適應混合",F="固定四帶權重",
           Half="各半混合",Scalar="整譜單一動態權重",Strict="只用原訓練資料學權重",
           Hplus="H² 加校準資料",Perm="組間錯配權重",Oracle="真值理想下限")
LOADS=dict(R="純電阻",low="低電阻",high="高電阻",RC="串聯 RC",RL="串聯 RL")
def read(name):
    with (d.OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        tab=list(csv.DictReader(f))
    for r in tab:
        for k,v in r.items():
            if k in ("length","group","load","best") or v=="":
                continue
            r[k]=float(v)
            if r[k].is_integer():
                r[k]=int(r[k])
    return tab

def ci(row,key,prefix="adj"):
    return f"[{row[prefix+'lo_'+key]:+.3f}, {row[prefix+'hi_'+key]:+.3f}]"

def subset(rows):
    return [r for r in rows if r["outside"]]

def tag(r):
    return f"{r['length']} m、{LOADS[r['load']]}、{r['snr']} dB"

def tally(rows):
    return sum(r["win"] for r in rows)

def allfits(rows):
    return sum(r["fit_wins"]==5 for r in rows)

def comparison(rows,k):
    return sum(r["M"]<r[k] for r in rows)

def markdown(data):
    cells=data["cells"]
    outer=subset(cells)
    summary={r["group"]:r for r in data["summary"]}
    fits=[r for r in read("fits") if r["group"]=="outside"]
    o=summary["outside"]
    passes=all(o["adjlo_"+k]>0 for k in d.REQUIRED)
    stable=passes and o["fit_wins"]==5 and tally(cells)==len(cells)
    fixed="支持分頻自動調權有額外平均增益" if o["adjlo_F"]>0 else (
          "固定四帶權重較好" if o["adjhi_F"]<0 else "尚無法確認自動調權優於固定四帶權重")
    avg="支持外推平均優於三者" if passes else "尚未同時通過三個外推平均比較"
    verdict="達到" if stable else "未達到"
    top=min(d.REQUIRED,key=lambda k:o[k])
    lines=[
        "# 通道特徵自適應混合｜相位補償與 H² 回歸", "",
        "目的為判斷只看含雜訊通道的四帶混合模型，能否在全新線長、負載與 SNR 下，"
        "穩定降低健康 XLPE 電纜入口阻抗的複數 RMSE。", "",
        "[互動式結果](../../reports/html/channel_blend.html) · "
        "[事前規格](../../experiments/channel_blend/protocol.md) · "
        "[模型及重跑說明](../../experiments/channel_blend/README.md) · "
        "[175 格數據](../../results/channel_blend/v1/cells_checked.csv) · "
        "[各次重訓](../../results/channel_blend/v1/fits.csv) · "
        "[分組結果](../../results/channel_blend/v1/summary.csv)", "",
        "## 結論", "",
        f"- **平均表現**　{avg}。外推合併誤差為 {o['M']:.4f} Ω。原三者中以 {LABEL[top]} 的 "
        f"{o[top]:.4f} Ω 最低，混合的改善幅度為 {100*(o[top]-o['M'])/o[top]:+.2f}%。",
        f"- **穩定性**　{verdict}事前標準。五批訓練有 {o['fit_wins']}/5 批在外推平均同時勝過三者，"
        f"合併重訓後有 {tally(outer)}/105 個外推條件、{tally(cells)}/175 個全部條件同時勝過三者。"
        f"若要求每格的五次重訓都勝出，分別為 {allfits(outer)}/105 與 {allfits(cells)}/175。",
        f"- **調權本身的價值**　{fixed}。相對同校準資料學到的固定分頻比例，"
        f"改善 {o['D_F']:+.3f} Ω，校正區間 {ci(o,'F')} Ω。", "",
        "外推合併涵蓋 400–500、900–1,000、1,000–1,100 m，五類負載與七級接收 SNR。"
        "所有區間含下界、不含上界。每格和彙總都先等權平均複數平方誤差再開根號。"
        "改善量為對照減自適應混合，正值代表混合誤差較低。", "",
        "### 怎麼解讀平均優勢", "",
        f"七個 SNR 各自合併線長和負載後，混合的誤差都低於原三者。"
        f"在沒有真實 SNR 輸入時，模型提供給相位補償的平均權重由 0 dB 的 "
        f"{summary['snr_0']['w_mean']:.1%} 上升到 30 dB 的 {summary['snr_30']['w_mean']:.1%}。"
        "這是依觀測變化的結果，沒有證明模型能準確量到 SNR。", "",
        "平均優勢依賴額外校準資料。只用原始純電阻訓練集做折外學習時，"
        f"外推誤差 {o['Strict']:.3f} Ω，高於原 H² 的 {o['H2']:.3f} Ω。給 H² 同一批校準標記後，"
        f"主混合仍低 {o['Hplus']-o['M']:.3f} Ω，但在串聯 RC 負載，加入校準資料的 H² "
        f"達 {summary['load_RC']['Hplus']:.3f} Ω，低於混合的 {summary['load_RC']['M']:.3f} Ω。"
        "所以這次能支持的是在指定校準與模擬分布下的外推平均改善。", "",
        "## 外推平均和重訓變異", "",
        "| 對照 | 對照 RMSE | 改善量 | 訓練與測試重抽 | 僅測試重抽 | 各批改善範圍 | 混合勝出格數 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k in d.REFS:
        lines.append(f"| {LABEL[k]} | {o[k]:.3f} | {o['D_'+k]:+.3f} | {ci(o,k)} | "
                     f"{ci(o,k,'fixed')} | {o['min_'+k]:+.3f} 至 {o['max_'+k]:+.3f} | "
                     f"{comparison(outer,k)}/105 |")
    lines+=["","單位 Ω。四個主要差值採 Bonferroni 校正的 98.75% 配對區間。"
            "主分析同時重抽五批訓練及 180 個測試組共 10,000 次。只重抽測試組的結果用於辨認重訓敏感度。"
            "重訓只有五批，區間是近似估計，未涵蓋模擬器和實機的差異。","","| 重訓 | 原版 | 相位補償 | H² | 自適應混合 | 固定四帶 | 相對原三者最佳 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in fits:
        lines.append(f"| {r['fit']} | {r['E']:.3f} | {r['P']:.3f} | {r['H2']:.3f} | "
                     f"{r['M']:.3f} | {r['F']:.3f} | {min(r[k] for k in d.REQUIRED)-r['M']:+.3f} |")
    lines+=["", "## 線長、負載與雜訊的影響", "",
            "表中 RMSE 單位為 Ω。勝出格數按每格配對原三者中誤差最小者計算。"
            "w 為四帶中相位補償的平均占比，剩餘比例由 H² 提供。格子共用測試組，"
            "勝出格數及後續子群屬描述性結果。"]
    sections=[
        ("依線長合併五種負載及七級 SNR",
         [(l+" m","length_"+l,[r for r in cells if r["length"]==l]) for l in d.NAMES]),
        ("依負載合併三個外推區間及七級 SNR",
         [(LOADS[k],"load_"+k,[r for r in outer if r["load"]==k]) for k in d.LOAD]),
        ("依 SNR 合併三個外推區間及五種負載",
         [(str(k)+" dB","snr_"+str(k),[r for r in outer if r["snr"]==k]) for k in d.SNRS])]
    for title,grid in sections:
        lines+=["","### "+title,"",
                "| 條件 | 原版 | 相位補償 | H² | 自適應混合 | 改善量對最佳 | 勝出格數 | 平均 w |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for label,key,rows in grid:
            r=summary[key]
            lines.append(f"| {label} | {r['E']:.3f} | {r['P']:.3f} | {r['H2']:.3f} | "
                         f"{r['M']:.3f} | {r['margin']:+.3f} | {tally(rows)}/{len(rows)} | {r['w_mean']:.1%} |")
    lines+=["","各負載組或 SNR 組的勝出格數和合併誤差不必一致。"
            "格數只看當格勝負，合併 RMSE 也受差距大小影響。"
            "例如高電阻組的 21 格合併重訓後都勝過原三者，但每次重訓均勝出的只有 13 格。"
            "1,000–1,100 m 的合併誤差高於 H²，這個區間有較大的退步個案。", "",
            "### 逐格對照與限制", "",
            "沿用上輪的近界純電阻對照，另列同 SNR 的短線、更長線及複數負載。"
            "末兩項依事後的外推最大增益與最大退步選出，只供定位失效。", "",
            "| 條件 | 原版 | 相位補償 | H² | 混合 | 對最佳差值 | 理想下限 | 五批勝次 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    choices=[r for r in outer if r["snr"]==20 and (r["load"]=="R" or
             (r["length"]=="900-1000" and r["load"] in ("RC","RL")))]
    choices+=[max(outer,key=lambda r:r["margin"]),min(outer,key=lambda r:r["margin"])]
    for r in choices:
        lines.append(f"| {tag(r)} | {r['E']:.3f} | {r['P']:.3f} | {r['H2']:.3f} | "
                     f"{r['M']:.3f} | {r['margin']:+.3f} | {r['Oracle']:.3f} | {r['fit_wins']}/5 |")
    lines+=["","## 哪部分帶來改善", "",
            "| 模型或診斷 | 外推 RMSE | 組間 P95 | 對照減混合 | 同時勝過原三者的格數 |",
            "|---|---:|---:|---:|---:|"]
    for k in ("E","P","H2","M","F","Half","Scalar","Strict","Hplus","Perm","Oracle"):
        count=sum(r[k]<min(r[x] for x in d.REQUIRED) for r in outer)
        name=LABEL[k]
        win="—" if k in (*d.REQUIRED,"Perm","Oracle") else f"{count}/105"
        delta="—" if k=="M" else f"{o[k]-o['M']:+.3f}"
        lines.append(f"| {name} | {o[k]:.3f} | {o['p95_'+k]:.3f} | {delta} | {win} |")
    failures=[r for r in outer if not r["win"]]
    impossible=sum(r["Oracle"]>=min(r[k] for k in d.REQUIRED) for r in failures)
    lines+=["","組間 P95 先在每個配對組內合併重訓、兩筆負載和指定條件，再計算 180 組 RMSE 的第 95 百分位。",
            "",f"- **校準資料**　主模型的兩個專家與原方法完全相同，只有權重使用額外 45 個線長。"
            f"只用原訓練家族五折折外預測學權重時，誤差為 {o['Strict']:.3f} Ω。"
            f"H² 也取得全部校準標記並重擬合時為 {o['Hplus']:.3f} Ω。"
            "折外版還改變了學權重時專家的訓練量和資料分布，不能單獨量化每一種影響。",
            f"- **四帶與整譜**　四帶比單一動態權重的改善量為 {o['Scalar']-o['M']:+.3f} Ω。"
            f"外推條件中，四帶平均相位補償占比依低頻至高頻為 "
            + "、".join(f"{o['w'+str(k)]:.1%}" for k in range(1,5))+"。各頻帶的均值不能直接解讀為各自對總誤差的貢獻。",
            f"- **權重與通道配對**　在同一條件內將權重循環交給下一個測試組後，誤差變化 "
            f"{o['Perm']-o['M']:+.3f} Ω。只保留同格權重分布，檢查逐筆對應是否重要。",
            f"- **理想下限**　外推中 {len(failures)} 格未同時勝過三者，其中 {impossible} 格"
            "即使知道真值、逐筆逐帶選最佳 0 至 1 權重仍無法同時勝出。"
            "其餘格有數學改善空間，實際能否只靠通道辨認理想比例仍未確定。"
            "理想下限與組間錯配都只用於診斷。", "",
            "### 低電阻限制和下一輪", "",
            "17 個無法嚴格勝出的外推條件全部落在 15–25 Ω。"
            "其中 11 格即使以真值取最佳比例，仍不及原版 LS-SVM。"
            "另外 6 格位於 400–500 m、5 至 30 dB 的已測級別，最佳混合只能追平純相位補償。"
            "這個限制只針對目前兩個專家、每帶一個介於 0 與 1 的實數權重和本批樣本。", "",
            "若希望改善最差條件，下一輪可把原版 LS-SVM 加為第三個可選模型，"
            "和目前模型、單一動態權重以及加入校準資料的 H² 一起比較。"
            "應在新測試組評估低阻退步是否縮小，並保留全條件的平均與尾端檢查。"
            "本輪已經看過這批資料，不能再作新設計的獨立確認。", "",
            "## 設計和適用範圍", "",
            "1. 每批 210 個 500–900 m 線長，每條兩個 25–100 Ω 電阻，訓練三個 20 dB 專家。"
            "額外 45 個同區間校準線長涵蓋五種負載和七級接收 SNR，共 3,150 筆。"
            "測試時不提供 SNR 級別，與上輪固定 20 dB 設定對齊。"
            "主模型見過負載類別與 SNR 範圍，外推指線長，沒有證明對未知負載類別泛化。",
            "2. 另抽 180 個測試組，每組含五個獨立抽樣的線長，以及跨條件共用的兩個電阻分位。"
            "共 900 個新測試線長、9,000 個物理條件、63,000 筆含雜訊通道。"
            "逐格 95% 區間未校正。五批重訓共用測試組，不把頻點或重訓當成獨立電纜。",
            "3. 負載為 25–100 Ω、15–25 Ω、100–110 Ω 電阻，以及原電阻分別串接電容或電感的兩種情境。"
            "在 10 MHz 電抗分別為 −25 和 +25 Ω。固定 v2 RLGC、50 Ω 訊源、理想同步與指定接收 SNR。"
            "用 32 個 OFDM 符號經平均 LS 的等分布高斯雜訊模擬，取 928 個頻點。"
            "未涵蓋固定底噪、時鐘或增益偏差、其他材料、實體量測或老化。",
            "4. 各帶使用通道幅度、相鄰相角、複數相關和與訓練通道的距離。"
            "透過加權 ExtraTrees 預測 w，輸出為 w × 相位補償預測 + (1−w) × H² 預測。"
            "共 34 個特徵。只用含雜訊通道及凍結的訓練參數。"
            "此任務未指定容許誤差或延遲，沒有驗證部署成本與工程門檻。", "",
            "### 數值核對紀錄", "",
            "事後查核時，500–800 m、低電阻、15 dB 的第 4 批因加總順序產生約 2.22×10⁻¹⁶ Ω 的差異。"
            "保留原始計分，另將勝次統計中差距不超過 10⁻¹² Ω 視為數值平手。"
            "此容差僅用於處理浮點誤差。涉及 15 格的組間勝次和其中 1 格的單批勝次，"
            "所有 175 格合併勝負、全五批皆勝的格數、RMSE、校正區間及主要結論均不變。"
            "作為事後敏感度分析，若要求每格至少改善 0.01 Ω，外推勝出數由 57 降至 48。", "",
            "[原始分數](../../results/channel_blend/v1/cells.csv) · "
            "[平手修正清單](../../results/channel_blend/v1/numerical_ties.csv) · "
            "[獨立模型檔](../../results/channel_blend/v1/hybrid_fit1.npz) · "
            "[NumPy 推論](../../experiments/channel_blend/predict.py) · "
            "[參數封存](../../results/channel_blend/v1/locked.json) · "
            "[驗證記錄](../../results/channel_blend/v1/verified.json)"]
    return "\n".join(lines)+"\n"

def generate():
    proof=d.read(d.OUT/"verified.json")
    for name,sha in proof["saved"].items():
        assert d.sha(d.OUT/name)==sha
    data={"summary":read("summary"),"cells":read("cells_checked")}
    assert len(data["cells"])==175
    md=d.ROOT/"docs/experiment_log/channel_blend.md"
    html=d.ROOT/"reports/html/channel_blend.html"
    body=(d.HERE/"dashboard.html").read_text(encoding="utf8")
    assert body.count("__DATA__")==1
    payload=json.dumps(data,allow_nan=False,separators=(",",":"))
    md.parent.mkdir(parents=True,exist_ok=True)
    html.parent.mkdir(parents=True,exist_ok=True)
    md.write_text(markdown(data),encoding="utf8")
    html.write_text(body.replace("__DATA__",payload),encoding="utf8")
    print(md,html,sep="\n")

if __name__=="__main__":
    generate()
    import sys
    sys.path.insert(0, str(d.ROOT))
    from scripts.publish import catalogue
    catalogue()
