"""Build the local catalogue. No model fitting or blind evaluation."""
import re
import shutil
from html import escape, unescape
from urllib.parse import quote

if __package__:
    from . import report_pages as pages
    from . import research_progress as progress
else:
    import report_pages as pages
    import research_progress as progress

ROOT, RESULTS, HTML = pages.ROOT, pages.RESULTS, pages.HTML
REPORTS = HTML.parent
ITEMS = {
    "01_baseline": ("阻抗反演基準", "阻抗回歸實驗報告", "平均阻抗、Ridge、LS-SVM 與 VMD 的逐筆頻譜"),
    "02_ablation": ("VMD 特徵消融", "VMD消融實驗", "六種輸入特徵與 45 個測試家族的配對比較"),
    "03_snr": ("訊噪比與抗雜訊", "SNR抗雜訊實驗", "固定 20 dB 與各訊噪比分別訓練"),
    "04_pca": ("主成分分析", "pca", "對數幅值與實虛部 PCA 的八維壓縮"),
    "05_feature_fusion": ("統計與 PCA 特徵融合", "統計與PCA特徵融合", "十二組輸入、三種訓練方式與七級訊噪比"),
    "06_model_comparison": ("傳統機器學習比較", "傳統機器學習比較", "隨機森林、XGBoost、LightGBM 與 LS-SVM"),
    "07_deep_learning": ("深度學習", "07_deep_learning", ""),
    "08_fault_detection": ("故障偵測", "08_fault_detection", ""),
    "09_multitask_learning": ("多任務學習", "09_multitask_learning", ""),
    "10_physics_informed": ("物理約束", "10_physics_informed", ""),
    "11_generalization": ("未見線長與負載的泛化", "generalization", "跨條件誤差、失效診斷與二埠模型"),
    "12_learning_curve": ("學習曲線", "learning-curve", "固定驗證家族，追蹤訓練資料量的影響"),
    "13_length_pilot": ("900 m 邊界的配對先導", "length-pilot", "相同負載下，對照區間內與跨界預測"),
    "14_fair_comparison": ("3,600 筆模型與特徵比較", "fair3600", "比較輸入特徵與輸出壓縮的影響"),
    "15_band_mechanism": ("四頻段統計的作用", "band-physics", "頻段物理、特徵權重與線長外推"),
    "channel_blend": ("通道特徵自適應混合", "channel_blend", "相位補償與 H² 回歸的平均改善與低電阻限制"),
    "phase_transfer": ("相位補償與跨線長測試", "phase_transfer", "原始回歸、相位補償與逐頻 H² 的互動比較"),
}
MIXED = "PCA與混合SNR完整比較.html"


def link(path, label):
    return f'<a href="{quote(path)}">{escape(label)}</a>'


def navigation(path, home="index.html", related=()):
    """Insert a single return link even in legacy pages with an implicit body."""
    content = path.read_text(encoding="utf-8-sig")
    start, end = "<!--catalog-start-->", "<!--catalog-end-->"
    links = [link(home, "← 實驗首頁"), *(link(p, t) for p,t in related if (path.parent/p).is_file())]
    bar = (start + '<div id="experiment-nav" role="navigation" aria-label="實驗導覽">'
           '<style>#experiment-nav{display:flex;align-items:center;gap:18px;flex-wrap:wrap;'
           'max-width:1120px;margin:12px auto;padding:0 4%;font:600 15px/1.6 system-ui,sans-serif}'
           '#experiment-nav a{color:#00655b;background:#e0f0eb;text-decoration:none;'
           'border-radius:30px;padding:8px 15px}#experiment-nav a:hover{text-decoration:underline}'
           '@media print{#experiment-nav{display:none}}</style>' + "".join(links) + '</div>' + end)
    if start in content:
        left, rest = content.split(start, 1)
        _, right = rest.split(end, 1)
    else:
        body = re.search(r"<body\b[^>]*>", content, re.I)
        first = re.search(r"<(?:header|main|h1|section|div|article|nav|p)\b", content, re.I)
        if not body and not first:
            raise ValueError(f"Missing HTML body: {path}")
        pos = body.end() if body else first.start()
        left, right = content[:pos], content[pos:]
    new = left + bar + right
    if new != content:
        path.write_text(new, encoding="utf8")


def catalogue(completed=None):
    HTML.mkdir(parents=True, exist_ok=True)
    extras = []
    for path, label in [(MIXED,"03–04 混合 SNR"),("phase2.html","第二階段比較"),
                        ("../figures/實驗結果圖/index.html","結果圖集")]:
        if (HTML/path).is_file():
            navigation(HTML/path, "../../html/index.html" if path.startswith("../") else "index.html")
            extras.append(link(path, label))
    snapshot = ROOT / "docs/experiment_log/band_mechanism_study.html"
    if snapshot.is_file():
        # Same path depth, so the original relative references remain valid.
        shutil.copyfile(snapshot, HTML/"band-study.html")
    band = [("band-study.html","實驗 15 完整紀錄"), ("band-physics.html","頻段物理"),
            ("band-weights.html","特徵權重"), ("length-extrapolation.html","線長外推")]
    for file, _ in band:
        if (HTML/file).exists():
            navigation(HTML/file, related=[(p,t) for p,t in band if p != file and
                                          (file == "band-study.html" or p == "band-study.html")])

    rows, records = [], []
    pending = partial = 0
    folders = {d.name for d in (ROOT/"experiments").iterdir()
               if d.is_dir() and re.match(r"^\d+_", d.name)}
    folders.update(ITEMS)
    def number_of(stage):
        if stage == "channel_blend":
            return "16"
        return stage.split("_")[0] if stage[0].isdigit() else "φ"

    def order(stage):
        number = number_of(stage)
        return (int(number) if number.isdigit() else float("inf")), stage

    for stage in sorted(folders, key=order):
        number = number_of(stage)
        title, stem, desc = ITEMS.get(stage, (stage.split("_",1)[1].replace("_"," "),stage,""))
        path = HTML / (stem + ".html")
        status = ""
        if not path.is_file():
            status = "預留" if not desc else "待產生"
            pending += 1
            path = HTML / f"pending-{stage}.html"
            desc = "尚無實驗結果" if status == "預留" else "本機尚未產生報告"
            pages.write(path, number, title, desc+"。", f'<p>實驗目錄　<code>{escape(stage)}</code></p>')
        elif not desc:
            match = re.search(r"<title>(.*?)</title>", path.read_text(encoding="utf-8-sig"), re.I | re.S)
            if match:
                title = unescape(match[1].strip())
            desc = "實驗報告"
        elif stage == "14_fair_comparison" and "驗證進行中" in path.read_text(encoding="utf8"):
            status = "驗證中"
            partial += 1
        if path.name != "band-physics.html":
            related = [(MIXED, "混合 SNR 互動比較")] if number in ("03","04") else []
            navigation(path, related=related)
        records.append((stage, number, title, path.name, status))
        flag = f'<i>{status}</i>' if status else ""
        css = " pending" if path.name.startswith("pending-") else ""
        rows.append(f'<a class="item{css}" data-stage="{escape(stage)}" href="{quote(path.name)}">'
                    f'<span class="id">{number}</span><span class="copy"><strong>{escape(title)}</strong>'
                    f'<span>{escape(desc)}</span></span>{flag}<span class="arrow" aria-hidden="true">→</span></a>')
    count = f"{len(rows)-pending-partial} 份報告　·　{partial} 項驗證中　·　{pending} 項尚無報告"
    template = (ROOT / "scripts/catalog.html").read_text(encoding="utf8")
    if "<!--progress-->" in template:
        progress.sync(ROOT, HTML, records, completed)
        template = template.replace("<!--progress-->",
            f'<a class="progress" href="{progress.PAGE}">研究主線與進度 →</a>')
    page = (template.replace("<!--count-->", count).replace("<!--extras-->", "".join(extras))
            .replace("<!--entries-->", "\n".join(rows)))
    progress.write_changed(HTML/"index.html", page)
    print(count, HTML/"index.html")


def refresh(completed=None):
    """Rebuild summaries from local results, also for a partial pipeline."""
    if (RESULTS / "04_pca/metrics.csv").is_file():
        pages.pca()
    if any((RESULTS / "11_generalization" / file).exists() for file in
           ("summary.csv", "two_port.csv", "diagnosis/models.csv", "coverage_3000/summary.csv")):
        pages.generalization()
    if (RESULTS / "12_learning_curve/summary.csv").is_file():
        pages.learning_curve()
    if (RESULTS / "13_length_pilot/summary.csv").is_file():
        pages.pilot()
    catalogue(completed)


def publish(completed=None):
    if __package__:
        from .plot_results import generate
        from .phase2_report import report
    else:
        from plot_results import generate
        from phase2_report import report
    for name in ["html", "figures", "tables"]:
        (REPORTS / name).mkdir(parents=True, exist_ok=True)
    generate()
    report()
    for stage in [*ITEMS, "03_snr/mixed"]:
        for file in ["metrics.csv", "summary.csv", "paired.csv"]:
            src = RESULTS / stage / file
            if src.exists():
                shutil.copy2(src, REPORTS / "tables" / (stage.replace("/", "_") + "_" + file))
    for image in (RESULTS / "matlab").rglob("*.png"):
        shutil.copy2(image, REPORTS / "figures" / "_".join(image.relative_to(RESULTS / "matlab").parts))
    refresh(completed)


if __name__ == "__main__":
    refresh()
