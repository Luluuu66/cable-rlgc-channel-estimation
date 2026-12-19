"""Publish local reports and selected figures without altering model outputs."""
from pathlib import Path
from html import escape
from urllib.parse import quote
import csv
import shutil

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
ITEMS = [
    ("01_baseline", "阻抗反演基準", "阻抗回歸實驗報告", "查看 90 筆測試頻譜與平均、Ridge、LS-SVM、VMD 的比較。"),
    ("02_ablation", "VMD 消融", "VMD消融實驗", "比較六種特徵組合與 45 個家族的誤差。"),
    ("03_snr", "訊噪比與抗雜訊", "SNR抗雜訊實驗", "比較固定 20 dB 模型和每個強度各自訓練。"),
    ("04_pca", "主成分分析", "PCA與混合SNR完整比較", "與 03_snr/mixed 共用報告，包含幅值與實虛部 PCA。"),
    ("05_feature_fusion", "特徵融合", "統計與PCA特徵融合", "比較十二種特徵設計、三種訓練方式及七種訊噪比。"),
    ("06_model_comparison", "傳統機器學習", "傳統機器學習比較", "隨機森林、XGBoost、LightGBM 與兩種 LS-SVM 對照。"),
]


def publish():
    if __package__:
        from .plot_results import generate
    else:
        from plot_results import generate
    generate()
    for name in ["html", "figures", "tables"]:
        (REPORTS / name).mkdir(parents=True, exist_ok=True)
    items = []
    for stage, title, page, desc in ITEMS:
        filename = page + ".html"
        assert (REPORTS / "html" / filename).is_file()
        items.append(
            f'<a href="{quote(filename)}"><small>{escape(stage)}</small><h2>{title}</h2>{desc}</a>'
        )
    for stage in [item[0] for item in ITEMS] + ["03_snr/mixed"]:
        for file in ["metrics.csv", "summary.csv", "paired.csv"]:
            src = RESULTS / stage / file
            if src.exists():
                shutil.copy2(src, REPORTS / "tables" / (stage.replace("/", "_") + "_" + file))
    for image in (RESULTS / "matlab").rglob("*.png"):
        shutil.copy2(
            image, REPORTS / "figures" / "_".join(image.relative_to(RESULTS / "matlab").parts)
        )
    with (RESULTS / "03_snr/mixed/summary.csv").open(encoding="utf8") as f:
        (e,) = [r for r in csv.DictReader(f) if r["mode"] == "mix" and r["model"] == "E"]
    page = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>電纜研究｜實驗報告</title>
    <style>body{background:#f1f6f5;color:#143649;font:16px/1.7 "Segoe UI","Microsoft JhengHei",sans-serif;width:min(1050px,93%);margin:36px auto}
    article{padding:24px;background:#10384c;color:white;border-radius:16px}h1,h2{margin:4px 0 10px}b{color:#95f0d6}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:16px;margin:22px auto}a{background:white;color:inherit;text-decoration:none;border-radius:14px;padding:22px;border:1px solid #dbe7e3}small{color:#077565}a:hover,a:focus{outline:2px solid #13867b}</style>
    <article>健康電纜 v2　/　理想 OFDM 模擬<h1>電纜阻抗反演實驗報告</h1>
    訊噪比（SNR）描述訊號功率和雜訊功率的比值。均方根誤差（RMSE）越小越準。<br>
    混合訓練的 LS-SVM（最小平方支持向量機）使用通道響應與分頻段統計，合併 RMSE 為 <b>VALUE Ω</b>。</article>
    <main><a href="../figures/實驗結果圖/index.html"><small>01 – 06</small><h2>實驗結果圖</h2>查看阻抗頻率響應、預測誤差和測試集統計，下載 PNG 或 SVG。</a>CARDS</main>600 筆模擬條件，依電纜家族分割。以下結論限於探索性模擬，尚未進行實體量測及老化辨識。</html>"""
    (REPORTS / "html/index.html").write_text(
        page.replace("VALUE", format(float(e["pooled"]), ".4f"))
        .replace("CARDS", "".join(items))
        .replace("以下結論", "研究結論"),
        encoding="utf8",
    )


if __name__ == "__main__":
    publish()
