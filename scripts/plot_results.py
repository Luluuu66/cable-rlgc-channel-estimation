"""Render the six healthy-v2 test comparisons from saved metrics."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures/實驗結果圖"
INK, TEAL, BLUE, ORANGE = "#16334b", "#00796d", "#4179ad", "#bd5429"
LABEL = dict(A="複數通道 H", B="H + VMD 峰峰值", C="H + VMD 中心頻率",
             D="H + VMD", E="H + 分頻段統計", F="僅 VMD",
             db="幅值 PCA", complex="複數 PCA", H_db="H + 幅值 PCA",
             H_complex="H + 複數 PCA", full="H + 統計 + 幅值 PCA",
             short="統計 + 幅值 PCA")


def rows(stage, name="metrics"):
    with (ROOT / "results" / stage / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def frame(number, title, subtitle):
    fig = plt.figure(figsize=(12, 6.75), facecolor="white")
    fig.text(.05, .924, f"健康電纜 v2    /    阻抗反演                                      實驗   {number:02d}   /   06",
             color=TEAL, weight="bold", size=12)
    fig.text(.049, .829, title, size=23, weight="bold")
    fig.text(.05, .768, subtitle, size=13)
    fig.text(.05, .042, "理想 OFDM 模擬    /    測試集 45 個家族、90 筆樣本    /    各訊噪比沿用同一批電纜",
             size=11, color="#49647a")
    return fig


def bars(number, stage, title, names):
    data = {r["model"]: float(r["rmse_ohm"]) for r in rows(stage) if r["split"] == "test"}
    fig = frame(number, title, "20 dB    /    測試集均方根誤差 RMSE（Ω），越低越好")
    ax = fig.add_axes([.27, .15, .61, .555])
    keys = sorted(data, key=data.get)
    for i, k in enumerate(keys):
        v = data[k]
        color = TEAL if i == 0 else BLUE
        ax.barh(i, v, height=.55, color=color)
        ax.text(v + .085, i, f"{v:.4f}", va="center", weight="bold", color=color)
    ax.set_yticks(range(len(keys)), [names[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, max(data.values()) * 1.04)
    ax.grid(axis="x")
    return fig


def curves():
    fig = frame(3, "訓練訊噪比如何影響抗雜訊能力？",
                "LS-SVM    /    橫軸為測試訊噪比（dB），縱軸為測試 RMSE（Ω），三圖共用刻度")
    snr = list(range(0, 31, 5))
    data = rows("03_snr") + [r for r in rows("03_snr/mixed") if r["mode"] == "mix"]
    for i, key in enumerate("ADE"):
        ax = fig.add_axes([.087 + i * .31, .193, .262, .39])
        for mode, label, color, style in [
            ("fixed20", "固定 20 dB 訓練", ORANGE, "s--"),
            ("matched", "各訊噪比分別訓練", BLUE, "o-"),
            ("mix", "七種訊噪比混合訓練", TEAL, "^:"),
        ]:
            values = {int(r["snr"]): float(r["rmse_ohm"]) for r in data
                      if r["model"] == key and r["mode"] == mode}
            ax.plot(snr, [values[s] for s in snr], style, label=label, color=color, lw=2.3)
        ax.set(xticks=snr, ylim=(2.5, 6.5), yticks=[3, 4, 5, 6])
        ax.set_title(LABEL[key], pad=12, weight="bold")
        ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.51, .695),
               ncol=3, frameon=False)
    return fig


def matrix(number, title, subtitle, labels, columns, values):
    fig = frame(number, title, subtitle)
    ax = fig.add_axes([.265, .12, .69, .55])
    a = np.array(values)
    ax.imshow(a, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "error", ["#b2e7dd", "#f5f8fa", "#f6d6c5"]), aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(labelsize=11.5, pad=6)
    for (i, j), value in np.ndenumerate(a):
        best = value == a.min()
        if best:
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, color=TEAL))
        ax.text(j, i, f"{value:.4f}", ha="center", va="center",
                color="white" if best else INK, weight="bold" if best else "normal")
    return fig


def fusion():
    scores = {(r["model"], r["mode"]): float(r["pooled"])
              for r in rows("05_feature_fusion", "summary")}
    keys = sorted(LABEL, key=lambda k: scores[k, "mix"])
    return matrix(5, "十二種特徵組合的阻抗反演誤差",
                  "LS-SVM    /    0–30 dB 合併測試 RMSE（Ω），依混合訓練誤差排序，深綠色為全表最低值",
                  [LABEL[k] for k in keys], ["固定 20 dB", "各訊噪比分別訓練", "混合訓練"],
                  [[scores[k, m] for m in ("fixed20", "matched", "mix")] for k in keys])


def models():
    scores = {(r["model"], r["key"]): float(r["rmse"])
              for r in rows("06_model_comparison", "summary")}
    names = dict(LS="LS-SVM", LS128="LS-SVM 投影至 128 維", XGB="XGBoost",
                 LGB="LightGBM", RF="隨機森林")
    keys = ["A", "D", "E", "H_db"]
    return matrix(6, "五種模型設定與四種通道特徵的比較",
                  "0–30 dB 混合訓練    /    合併測試 RMSE（Ω），越低越好，深綠色為全表最低值",
                  list(names.values()), [LABEL[k] for k in keys],
                  [[scores[m, k] for k in keys] for m in names])


def spectra():
    """Compare the same test cable as the original MATLAB sample plot."""
    root = ROOT / "results"
    with np.load(root / "01_baseline/test.npz") as d:
        ids, hz, truth = d["sample_id"], d["freq_hz"], d["truth"]
        baseline = [d["vmd_lssvm"], d["lssvm"]]
    idx, = np.flatnonzero(ids == 1)
    with (ROOT / "datasets/healthy/v2_600_32sym/samples.csv").open(encoding="utf-8-sig") as f:
        sample, = [r for r in csv.DictReader(f) if int(r["sample_id"]) == 1 and r["split"] == "test"]
    cable = f"{float(sample['length_m']):.2f} m   /   負載 {float(sample['load_ohm']):.2f} Ω"
    x = hz / 1e6

    def single(stage, *keys):
        with np.load(root / (stage + ".npz")) as d:
            np.testing.assert_array_equal(ids, d["sample_id"])
            np.testing.assert_allclose(truth, d["truth"])
            return [d[k] for k in keys]

    def mixed(stage, db):
        with np.load(root / (stage + ".npz")) as d:
            np.testing.assert_array_equal(ids, d["sample"])
            snrs = d["snrs"] if "snrs" in d else np.arange(0, 31, 5)
            j, = np.flatnonzero(snrs == db)
            return d["pred"][j]

    stat = mixed("03_snr/mixed/mix_E", 20)
    cases = [
        ("基準模型", 20, ["H + VMD", "僅 H"], baseline),
        ("特徵消融", 20, ["H + 分頻段統計", "H + VMD"], single("02_ablation/test", "E", "D")),
        ("低訊噪比測試｜H + 分頻段統計", 0, ["混合訓練", "固定 20 dB 訓練"],
         [mixed("03_snr/mixed/mix_E", 0), *single("03_snr/test_00", "fixed20_E")]),
        ("主成分分析", 20, ["H + 幅值 PCA", "H + 複數 PCA"],
         single("04_pca/test", "H_db", "H_complex")),
        ("特徵融合｜混合訓練", 20, ["H + 分頻段統計", "H + 統計 + 幅值 PCA"],
         [stat, mixed("05_feature_fusion/mix_full", 20)]),
        ("模型比較｜混合訓練，H + 分頻段統計", 20, ["LS-SVM", "XGBoost"],
         [stat, mixed("06_model_comparison/XGB_E", 20)]),
    ]
    for n, (title, db, labels, preds) in enumerate(cases, 1):
        fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex="col",
                                 gridspec_kw={"width_ratios": [1.6, 1]})
        fig.subplots_adjust(left=.09, right=.975, top=.79, bottom=.12, hspace=.16, wspace=.14)
        fig.text(.05, .938, f"0{n}   {title}", size=21, weight="bold")
        fig.text(.05, .892, f"測試樣本 1   /   {cable}   /   測試 SNR {db} dB"
                 + ("   /   LS-SVM" if n != 6 else ""), size=13)
        colors = ["#263746", "#0072bd", "#d95319"]
        for col, end in enumerate([x[-1], 2]):
            keep = x <= end
            axes[0, col].set_title("完整頻帶" if not col else "低頻放大（1–2 MHz）", pad=10)
            for row, ax in enumerate(axes[:, col]):
                ax.grid(True, lw=.7)
                ax.set_xlim(1, end if col else 30)
                ax.tick_params(labelsize=11, pad=5)
                if not col:
                    ax.set_ylabel(["阻抗實部（Ω）", "阻抗虛部（Ω）", "複數絕對誤差（Ω）"][row])
                    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
                for i, arr in enumerate([truth, *preds]):
                    if row == 2 and i == 0:
                        continue
                    z = arr[idx, keep]
                    y = [z.real, z.imag, abs(z - truth[idx, keep])][row]
                    ax.plot(x[keep], y, color=colors[i], lw=1.65 if col else .85,
                            linestyle="--" if i == 2 and col else "-",
                            marker="o" if col and i == 1 else None, ms=3)
            axes[2, col].set_ylim(bottom=0)
            axes[2, col].set_xlabel("OFDM 導頻頻率（MHz）")
        errors = [np.sqrt(np.mean(abs(p[idx] - truth[idx]) ** 2)) for p in preds]
        fig.legend(axes[0, 1].lines, ["模擬真值"] + [
            f"{label}（RMSE {err:.3f} Ω）" for label, err in zip(labels, errors)],
            loc="upper right", bbox_to_anchor=(.985, .995), frameon=False, fontsize=12)
        fig.text(.09, .025, "健康電纜 v2 模擬    /    RMSE 只計算樣本 1 的 928 個頻點。下排為每個頻點的複數阻抗差之模。", size=11)
        yield f"0{n}_spectrum", fig


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    font = next(f for f in ("Microsoft JhengHei", "Noto Sans CJK TC", "Microsoft YaHei")
                if any(t.name == f for t in font_manager.fontManager.ttflist))
    cards = []
    with plt.rc_context({"font.family": font, "font.size": 13, "text.color": INK, "axes.unicode_minus": False,
                         "axes.titlecolor": INK, "axes.axisbelow": True, "axes.linewidth": 0,
                         "xtick.color": INK, "ytick.color": INK, "grid.color": "#d8e3ea",
                         "xtick.major.size": 0, "ytick.major.size": 0}):
        for name, fig in [
            *spectra(),
            ("01_baseline", bars(1, "01_baseline", "四種阻抗預測方法的基準誤差",
                                 dict(mean="平均阻抗", ridge="Ridge", lssvm="LS-SVM",
                                      vmd_lssvm="H + VMD（LS-SVM）"))),
            ("02_ablation", bars(2, "02_ablation", "LS-SVM 特徵消融比較", LABEL)),
            ("03_snr", curves()),
            ("04_pca", bars(4, "04_pca", "八維 PCA 與其他 LS-SVM 輸入特徵的比較", LABEL)),
            ("05_feature_fusion", fusion()),
            ("06_model_comparison", models()),
        ]:
            for ext in ("png", "svg"):
                fig.savefig(OUT / f"{name}.{ext}", dpi=200)
            plt.close(fig)
            cards.append(f'<article><img loading="lazy" src="{name}.png" alt="{fig.texts[0 if "spectrum" in name else 1].get_text()}">'
                         f'<a download href="{name}.png">下載 PNG</a>　'
                         f'<a download href="{name}.svg">下載 SVG</a></article>')
    (OUT / "index.html").write_text(
        '<!doctype html><html lang="zh-Hant"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>阻抗反演實驗結果圖</title><style>body{max-width:1100px;margin:3% auto;'
        'background:#edf4f5;color:#16334b;font:16px/1.6 "Microsoft JhengHei",sans-serif}'
        'img{width:100%}article{background:white;margin:2em 0;padding:1em}a{color:#00796d}</style>'
        '<h1>阻抗反演實驗結果圖</h1>H 代表估測的複數通道響應。統計指四個頻段各自的對數幅值平均與標準差。'
        '各圖使用健康電纜模擬資料，合併結果含同一批電纜的重複觀測。'
        + '<h2>樣本 1 的頻率響應與預測誤差</h2>' + "".join(cards[:6])
        + '<h2>全測試集統計</h2>' + "".join(cards[6:]) + '</html>', encoding="utf8")


if __name__ == "__main__":
    generate()
