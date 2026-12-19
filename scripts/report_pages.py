"""Offline reports built directly from the saved experiment scores."""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
HTML = ROOT / "reports/html"


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty results: {path}")
    return rows


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in values)
        body.append(f'<tr><th scope="row">{escape(str(label))}</th>{cells}</tr>')
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def score(value):
    return f"{float(value):.4f}"


def sources(folder, files):
    return '<p class="links">' + "".join(
        f'<a href="../../results/{folder}/{file}">{label} ↗</a>'
        for file, label in files if (RESULTS / folder / file).is_file()) + '</p>'


def write(path, number, title, intro, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{number}　{escape(title)}｜電纜阻抗反演</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f7f8f5;color:#17343e;font:17px/1.8 system-ui,"Microsoft JhengHei",sans-serif}}
main{{width:min(920px,90%);margin:32px auto 80px}}h1,h2{{line-height:1.4;letter-spacing:-.02em}}
h1{{font-size:clamp(28px,5vw,44px);margin:.3em 0}}h2{{font-size:22px;margin:2em 0 .6em}}
b,a,strong{{color:#00695f}}a{{text-underline-offset:4px}}.intro{{font-size:1.15em;max-width:42em}}
.scroll{{overflow:auto;background:white;border-radius:16px;margin:18px 0}}
table{{width:100%;white-space:nowrap;border-collapse:collapse;font:16px/1.6 Consolas,"Microsoft JhengHei",monospace}}
th,td{{padding:11px 17px;text-align:right;border-bottom:1px solid #e3ebe9}}th:first-child{{text-align:left}}
thead{{background:#deeee9}}tbody tr:hover{{background:#f1f8f6}}img{{width:100%;border-radius:14px}}
footer,.links{{margin-top:30px;border-top:1px solid #cedbd9;padding-top:18px;font-size:15px;color:#49616b}}
.links{{display:flex;gap:16px;flex-wrap:wrap}}summary{{cursor:pointer;font-weight:bold}}details{{margin:16px 0}}
</style><body><main><b>XLPE　/　實驗 {number}</b><h1>{escape(title)}</h1>
<p class="intro">{intro}</p>{body}
<footer>健康電纜 v2 模擬。阻抗 RMSE 以複數誤差的模長平方取平均後開根號，單位為 Ω。研究尚未驗證實體電纜或老化辨識。</footer>
</main></body></html>""", encoding="utf8")


def pca():
    import numpy as np
    folder = "04_pca"
    out = RESULTS / folder
    metrics = read(out / "metrics.csv")
    scores = {}
    for split in ("validation", "test"):
        with np.load(out / f"{split}.npz") as data:
            for r in metrics:
                if r["split"] != split:
                    continue
                key = r["model"]
                err = abs(data[key] - data["truth"])
                rmse = np.sqrt(np.mean(err**2))
                np.testing.assert_allclose([rmse, err.mean()], [float(r["rmse_ohm"]), float(r["mae_ohm"])])
                scores[key, split] = score(rmse)
    ratios = {r["source"]: float(r["cumulative"]) for r in read(out / "variance.csv") if r["pc"] == "8"}
    labels = dict(A="原始通道 H", D="H ＋ VMD", E="H ＋ 四帶統計", F="只用 VMD",
                  db="只用幅值 PCA", H_db="H ＋ 幅值 PCA", complex="只用實虛部 PCA", H_complex="H ＋ 實虛部 PCA")
    intro = (f'20 dB 下，八個主成分保留對數幅值變異的 {ratios["db"]:.2%}。'
             f'只用這八個分數時測試 RMSE 為 <strong>{scores["db","test"]} Ω</strong>，'
             f'保留原始通道後為 <strong>{scores["H_db","test"]} Ω</strong>。')
    body = '<h2>同一批家族的驗證與測試</h2>' + table(
        ["LS-SVM 輸入", "驗證 RMSE（Ω）", "測試 RMSE（Ω）"],
        [(name, scores[key, "validation"], scores[key, "test"]) for key, name in labels.items()])
    body += (f'<p>把通道的實部與虛部串接後，八個主成分保留 {ratios["complex"]:.2%} 的變異。'
             '兩種 PCA 都只用訓練資料估計方向，固定八維以和 VMD、四帶統計比較。輸入變異保留率無法直接代表阻抗預測能力。</p>'
             '<p>600 筆資料依線長分成 210 個訓練家族、45 個驗證家族與 45 個測試家族。每個家族有兩個負載，測試家族已用於先前探索。</p>')
    body += sources(folder, [("metrics.csv", "完整指標"), ("variance.csv", "各主成分解釋變異"), ("paired.csv", "配對比較")])
    write(HTML / "pca.html", "04", "主成分分析與阻抗預測", intro, body)


def generalization():
    folder = "11_generalization"
    out = RESULTS / folder
    labels = dict(control="原測試對照", short="短線", long="長線", low="低電阻", high="高電阻", RL="串聯 RL", RC="串聯 RC")
    body = ""
    intro = "固定混合訓練的 LS-SVM 與四帶統計，改變線長或負載，觀察入口阻抗估計誤差。"
    if (out / "summary.csv").exists():
        rows = read(out / "summary.csv")
        values = {(r["case"], r["subset"]): r for r in rows}
        body += '<h2>七種條件的複數 RMSE</h2><p>每個家族有兩個負載，每個負載有七級訊噪比。嚴格對照剔除兩個原始負載超出訓練實際範圍的家族。惡化家族數按全部 45 個家族與原對照配對計算。</p>'
        body += table(["條件", "45 家族（Ω）", "嚴格 43 家族（Ω）", "惡化家族數"],
                      [(name, score(values[k,"all"]["rmse_ohm"]), score(values[k,"strict"]["rmse_ohm"]),
                        values[k,"all"]["worse"] if k != "control" else "—") for k, name in labels.items()])
    if (out / "diagnosis/models.csv").exists():
        body += '<h2>短線與 RC 的誤差來自哪裡？</h2><p>用真值投影到訓練阻抗能組合出的空間，可估計這類模型的誤差下限。下限占比以平方誤差計算。物理反演另使用名義 RLGC，僅作參照。</p>'
        body += table(["條件", "模型（Ω）", "投影下限（Ω）", "下限占比", "物理反演（Ω）"],
                      [(labels[r["test"]], score(r["rmse"]), score(r["floor"]), f'{float(r["floor_share"]):.1%}', score(r["physics"]))
                       for r in read(out / "diagnosis/models.csv") if r["train"] == "original"])
    if (out / "coverage_3000/summary.csv").exists():
        import numpy as np
        cov = {}
        for row in read(out / "coverage_3000/summary.csv"):
            size, case = row["total"], row["case"]
            with np.load(out / f"coverage_3000/{case}_{size}.npz") as bundle:
                rmse = np.sqrt(bundle["mse"].mean())
                np.testing.assert_allclose(rmse, float(row["rmse_ohm"]), rtol=1e-10)
                cov[size,case] = score(rmse)
        body += '<h2>增加原範圍內的訓練資料</h2><p>各欄為 RMSE（Ω）。驗證家族固定，其他三欄沿用已探索的測試條件。</p>'
        body += table(["總筆數", "驗證", "原測試", "短線", "串聯 RC"],
                      [(n, *(cov[n,k] for k in ("validation","control","short","RC"))) for n in sorted({n for n,k in cov}, key=int)])
    if (out / "two_port.csv").exists():
        body += '<h2>二埠模型與線長估計</h2><p>只看 20 dB、零額外延遲。二埠模型使用名義 RLGC，完整表另列 ±0.5 和 ±1 個取樣的延遲。</p>'
        body += table(["條件", "線長 MAE（m）", "估計線長 RMSE（Ω）", "已知線長 RMSE（Ω）"],
                      [(labels[r["case"]], score(r["length_mae_m"]), score(r["estimated_length_rmse_ohm"]), score(r["known_length_rmse_ohm"]))
                       for r in read(out / "two_port.csv") if float(r["delay_samples"]) == 0])
    body += sources(folder, [("summary.csv","配對與區間"),("bands.csv","分頻誤差"),("diagnosis/models.csv","失效診斷"),
                             ("coverage_3000/summary.csv","資料量對照"),("two_port.csv","二埠與延遲")])
    write(HTML / "generalization.html", "11", "未見線長與負載的泛化", intro, body)


def learning_curve():
    folder = "12_learning_curve"
    out = RESULTS / folder
    series = {}
    charts = ""
    for sub, end in [("",600),("extended",1200),("extended2400",2400),("extended3000",3000),("extended3600",3600)]:
        path = out / sub
        if not (path / "summary.csv").exists():
            continue
        rows = read(path / "summary.csv")
        for r in rows:
            n = int(r.get("families", r.get("families_train")))
            if n in (210, 510, 1110, 1260, 1410, 1560, 1710):
                value = float(r.get("mean_rmse", r.get("rmse")))
                if n in series and abs(series[n] - value) > 1e-8:
                    raise ValueError(f"Inconsistent validation RMSE at {n} families")
                series[n] = value
        if (path / "curve.png").exists():
            url = (path / "curve.png").relative_to(ROOT).as_posix()
            charts += f'<details><summary>至 {end:,} 筆的階段曲線</summary><img loading="lazy" src="../../{url}" alt="{end} 筆驗證學習曲線"></details>'
    first, last = min(series), max(series)
    intro = (f'固定 45 個驗證家族。訓練家族從 {first:,} 增至 {last:,} 時，'
             f'驗證 RMSE 從 <strong>{score(series[first])} Ω</strong> 變為 <strong>{score(series[last])} Ω</strong>。')
    body = '<h2>各批次的完整訓練集</h2><p>每個家族有兩筆負載。總筆數包含固定的 90 筆驗證與 90 筆測試，本頁只用驗證集評分。七級訊噪比重複觀測同一批電纜。</p>'
    body += table(["總筆數", "訓練家族", "訓練筆數", "驗證 RMSE（Ω）"],
                  [(f"{2*n+180:,}",f"{n:,}",f"{2*n:,}",score(series[n])) for n in sorted(series)])
    if (out / "extended3600/gains.csv").exists():
        body += '<h2>後期的配對改善量</h2><p>前一次誤差減去後一次誤差，正值代表改善。以 45 個驗證家族配對重抽 10,000 次。區間只反映這批家族的抽樣變異。</p>'
        body += table(["總筆數", "改善量（Ω）", "95% 區間（Ω）", "改善家族"],
                      [(r["from"]+" → "+r["to"], score(r["gain"]), score(r["lower"])+" 至 "+score(r["upper"]), r["families_improved"]+" / 45")
                       for r in read(out / "extended3600/gains.csv")])
    body += '<h2>階段曲線</h2><p>驗證家族曾反覆用於研究。這條曲線無法直接推論跨線長、跨負載或獨立盲測的誤差。</p>' + charts
    body += sources(folder, [("summary.csv","初期抽樣"),("extended2400/summary.csv","至 2,400 筆"),("extended3000/sensitivity.csv","中點敏感度"),
                             ("extended3600/snr.csv","分訊噪比"),("extended3600/trajectory.csv","家族軌跡")])
    write(HTML / "learning-curve.html", "12", "訓練資料量與驗證誤差", intro, body)


def pilot():
    folder = "13_length_pilot"
    out = RESULTS / folder
    values = {(r["model"],r["region"]): score(r["rmse_ohm"]) for r in read(out / "summary.csv")}
    labels = dict(mean="訓練平均", A="A　原始通道", E="E　原始通道＋四帶統計", D="D　原始通道＋VMD",
                  S="S　只用四帶統計", G="G　原始通道＋全頻統計", P_pool="P　打亂頻點後分組")
    intro = (f'20 dB 下，原始通道加四帶統計的內區 RMSE 為 <strong>{values["E","inside"]} Ω</strong>，'
             f'跨過 900 m 訓練邊界後為 <strong>{values["E","outside"]} Ω</strong>。')
    body = '<h2>相同負載，兩個線長區間</h2><p>使用 420 筆訓練、90 筆驗證，線長介於 500 至 900 m。測試含 45 對線長，每對共用兩個負載。內區為 800 至 900 m，外區為 900 至 1,000 m，皆不含右端點。</p>'
    body += table(["輸入或參照", "內區 RMSE（Ω）", "外區 RMSE（Ω）"],
                  [(name, values[k,"inside"], values[k,"outside"]) for k,name in labels.items()])
    body += '<h2>四帶統計的改善是否延續？</h2><p>以原始通道 A 減去四帶 E 的 RMSE，正值代表 E 較低。外區減內區衡量改善量跨界後的變化。配對重抽保留同一組的兩個負載與兩區觀測。</p>'
    names = dict(inside="內區", outside="外區", outside_minus_inside="外區減內區")
    body += table(["比較", "改善量（Ω）", "95% 配對區間（Ω）"],
                  [(names[r["region"]], score(r["gain_ohm"]), score(r["low"])+" 至 "+score(r["high"]))
                   for r in read(out / "contrasts.csv") if r["ref"]=="A" and r["candidate"]=="E"])
    body += '<p>P 合併 20 組置換的平方損失。這是配對先導研究，900 m 是抽樣分界，尚無證據顯示物理特性在此突變。</p>'
    body += sources(folder, [("summary.csv","全部模型"),("contrasts.csv","所有配對"),("validation_grid.csv","驗證選參")])
    write(HTML / "length-pilot.html", "13", "900 m 邊界的配對先導", intro, body)
