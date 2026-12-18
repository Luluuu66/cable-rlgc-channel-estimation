"""Render an offline, self-contained report using saved predictions and the pre-PR CSV."""
import base64
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
TREE = RESULT / "06_model_comparison"
MIX = RESULT / "03_snr/mixed"
OUT = ROOT / "reports/figures/phase2"
OUT.mkdir(exist_ok=True, parents=True)
S = list(range(0, 31, 5))
C = ["#00796d", "#4179ad", "#bd5429", "#7955a1", "#38495c"]
plt.rcParams.update({"font.family": "Microsoft JhengHei", "font.size": 12,
                     "axes.unicode_minus": False, "text.color": "#16334b",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "grid.color": "#d8e3ea"})


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def image(fig, name, title):
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.tight_layout(pad=1.2)
    fig.savefig(OUT / (name + ".svg"))
    png = OUT / (name + ".png")
    fig.savefig(png, dpi=135)
    plt.close(fig)
    return f'<img alt="{title}" src="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}">'


def table(headers, rows):
    return ('<div class="scroll"><table><tr>' + ''.join(f'<th>{x}</th>' for x in headers)
            + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row)
                                + '</tr>' for row in rows) + '</table></div>')


def audit():
    folder = ROOT / "datasets/processed/snr"
    truth = loadmat(folder / "noise_audit.mat")["H_reference"]
    noise, seeds, measured = [], set(), []
    for s in S:
        f = loadmat(folder / f"data_{s:02d}.mat", squeeze_me=True)
        seeds.update(f["noise_seed"])
        n = f["H"] - truth
        noise.append(n / np.linalg.norm(n, axis=0))
        measured.extend(abs(f["measured"] - s))
    assert len(seeds) == 4200
    corr = np.array([[np.max(abs((a.conj()*b).sum(axis=0))) for a in noise] for b in noise])
    peak = (corr - np.eye(7)).max()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for i in [0, 2, 4]:
        ax.plot(range(1, 65), noise[i][:64, 0].real, lw=1.3, label=f"{S[i]} dB", color=C[i//2])
    ax.legend(ncol=3, fontsize=10)
    ax.set(xlabel="頻點編號", ylabel="歸一化殘差實部", title="樣本 1 前 64 點")
    ax.grid()
    ax = axes[1]
    ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    for (i, j), x in np.ndenumerate(corr):
        ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=10, color="white" if i==j else "#16334b")
    ax.set(xticks=range(7), yticks=range(7), xticklabels=S, yticklabels=S,
           xlabel="SNR（dB）", ylabel="SNR（dB）", title="600 筆中最大的複數餘弦相似度")
    return image(fig, "noise", "不同 SNR 是否只改變了雜訊振幅？") + (
        f"<p>4,200 個種子無重複。每筆以估測通道減去無雜訊通道，除以各自的向量長度。"
        f"21 對 SNR 共 12,600 次比較，最大相似度 {peak:.4f}，成比例時為 1。"
        f"實測時域 SNR 最大偏差 {max(measured):.4f} dB。相似度檢查可排除等比縮放，不能單獨證明統計獨立。</p>")


def report():
    ref = read(ROOT / "tests/pre_phase2_pooled.csv")
    metrics = read(TREE / "metrics.csv")
    summary = sorted(read(TREE / "summary.csv"), key=lambda r: float(r["rmse"]))
    names = dict(LS="LS-SVM", LS128="LS-SVM 投影", XGB="XGBoost", LGB="LightGBM", RF="隨機森林")
    features = dict(A="H", D="H + VMD", E="H + 統計", H_db="H + 幅值 PCA")
    rows = []
    for r in summary:
        m, k = r["model"], r["key"]
        before = next(float(x["rmse"]) for x in ref if x["model"] == m and x["key"] == k)
        after = float(r["rmse"])
        rows.append([names[m], features[k], f"{before:.4f}", f"{after:.4f}", f"{after-before:+.4f}", f'{float(r["mae"]):.4f}'])
    best = rows[0]
    head = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>電纜阻抗反演｜第二階段重跑</title><style>
body{{max-width:1060px;margin:32px auto;padding:0 14px;background:#eef4f5;color:#16334b;font:16px/1.75 'Microsoft JhengHei',sans-serif}}
header,section{{padding:clamp(14px,3vw,34px);border-radius:18px;margin:18px 0;background:white}}
header{{background:#123448;color:white}}strong{{color:#88edd8}}h1,h2{{line-height:1.3;margin:.5em 0}}img,table{{width:100%}}
table{{border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:6px 12px;border-bottom:1px solid #dde7eb}}th,td:first-child{{color:#00685f}}tr:nth-child(even){{background:#f3f8f8}}.scroll{{overflow:auto}}a{{color:#95efde;margin-right:20px}}
</style><header>健康電纜 v2　/　第二階段　/　OFDM 模擬
<h1>{best[0]} 搭配 {best[1]}，合併測試 RMSE 最低<br><strong>{best[3]} Ω</strong></h1>
<p>比較四種輸入、五種模型設定。測試集含 45 個家族、90 筆電纜條件，各有 7 個 SNR，每筆 928 個複數頻點。合併 RMSE 先合併平方誤差再開根號，越低越好。</p>
<a href="#snr">抗雜訊</a><a href="#sample">阻抗曲線</a><a href="#tune">驗證選參</a><a href="#noise">雜訊核對</a></header>"""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for i, m in enumerate(names):
        y = [next(float(r["rmse_ohm"]) for r in metrics if r["model"]==m and r["key"]=="E" and int(r["snr"])==s) for s in S]
        ax.plot(S, y, "o-", color=C[i], label=names[m])
    ax.set(xticks=S, xlabel="測試 SNR（dB）", ylabel="RMSE（Ω）")
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    page = head + '<section><h2>01　混合訓練的模型比較</h2>' + image(fig,"models","相同輸入特徵下的測試誤差｜複數通道 + 分頻段統計")
    pairs = read(TREE / "paired.csv")
    for ref_id, target, label in [
        ("XGB_D","LS_E","LS-SVM 加分頻段統計相對於 XGBoost 加 VMD"),
        ("XGB_E","LS128_E","同用分頻段統計與 128 維輸出空間時，LS-SVM 投影相對於 XGBoost"),
        ("LGB_D","XGB_D","同用 VMD 時，XGBoost 相對於 LightGBM"),
    ]:
        r = next(x for x in pairs if x["ref"]==ref_id and x["tgt"]==target)
        page += (f'<p>{label}，RMSE 降幅為 {float(r["pct"]):.2f}%，'
                 f'家族配對重抽 95% 區間為 {float(r["lo"]):.2f}% 至 {float(r["hi"]):.2f}%。'
                 f'45 個家族有 {r["won"]} 個改善。</p>')
    page += '<p>重抽 10,000 次。區間跨零代表差異方向不明，未校正多重比較。表中輸入 H 代表估測複數通道，統計指四個頻段的對數幅值平均與標準差。</p>'
    page += table(["模型","輸入","舊 RMSE","新 RMSE","新減舊","新 MAE"],rows)
    page += """<p>單位均為 Ω。舊值來自版本 85e2952。樹模型同時更換雜訊和搜尋方式，不能把差異全部歸因於調參。投影對照將 LS-SVM 預測投影到樹模型共用的 128 維輸出空間。所有排名僅描述本批測試資料。</p></section>"""
    mixed = read(MIX / "metrics.csv")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    by_mode = []
    for i, (m, label) in enumerate([("mix","混合"), ("matched","各自訓練"), ("fixed20","固定 20 dB")]):
        y = [next(float(r["rmse_ohm"]) for r in mixed if r["mode"]==m and r["model"]=="E" and int(r["snr"])==s) for s in S]
        ax.plot(S, y, "o-", color=C[i], label=label)
        by_mode.append([label]+[f"{v:.4f}" for v in y]+[f"{np.sqrt(np.mean(np.square(y))):.4f}"])
    ax.set(xticks=S, xlabel="測試 SNR（dB）", ylabel="RMSE（Ω）")
    ax.grid()
    ax.legend()
    page += '<section id="snr"><h2>02　訓練條件的影響</h2>'+image(fig,"snr","LS-SVM｜複數通道 + 分頻段統計")
    page += table(["訓練"]+[f"{s} dB" for s in S]+["合併"],by_mode)+'</section>'
    with np.load(RESULT/"01_baseline/test.npz") as d:
        idx, = np.flatnonzero(d["sample_id"]==1)
        truth, f = d["truth"][idx], d["freq_hz"]/1e6
    curves = [("模擬真值",truth)]
    for name, path in [("LS-SVM",MIX/"mix_E.npz"),("XGBoost",TREE/"XGB_E.npz"),("LightGBM",TREE/"LGB_E.npz")]:
        with np.load(path) as d:
            assert d["sample"][idx]==1
            curves.append((name,d["pred"][S.index(20),idx]))
    fig, axes = plt.subplots(3,2,figsize=(12,8),sharex="col",gridspec_kw={"width_ratios":[1.6,1]})
    for j, stop in enumerate([30,2]):
        for i,(name,z) in enumerate(curves):
            for k, y in enumerate([z.real,z.imag,abs(z-truth)]):
                ax = axes[k,j]
                if k!=2 or i:
                    ax.plot(f,y,lw=1.25,label=name,color=[C[4],C[0],C[2],C[1]][i])
                ax.set_xlim(1,stop)
                ax.grid()
                if j==0:
                    ax.set_ylabel(["實部（Ω）","虛部（Ω）","絕對誤差（Ω）"][k])
        axes[-1,j].set_xlabel("頻率（MHz）")
    axes[0,0].legend(ncol=2,fontsize=9)
    page += '<section id="sample"><h2>03　同一條測試電纜的預測</h2>'+image(fig,"sample","樣本 1｜七種強度混合訓練，20 dB 測試，右側放大 1–2 MHz")
    page += '<p>固定採測試樣本 1，輸入為 H 加分頻段統計。左圖繪製全部 928 點，右圖只縮小視窗。未平滑或修改預測值。單一案例無法代表整體誤差。</p></section>'
    selected = [r for r in read(TREE/"validation.csv") if r["selected"]=="True"]
    assert len(selected)==12
    page += '<section id="tune"><h2>04　驗證集選出的設定</h2>'
    page += table(["模型","輸入","深度","學習率","每葉最少筆數（RF）","輪數範圍","中位數","驗證 RMSE"],
                  [[r["model"],features[r["key"]],r["depth"],r["rate"] or "—",r["leaf"] or "—",r["low"]+"–"+r["high"],r["median"],f'{float(r["rmse"]):.4f}'] for r in selected])
    page += """<p>提升樹的 128 個輸出各自使用驗證集提前停止，耐心值 50 輪，上限 2,000。RF 使用樹數檢查點，上限 800。各組依還原後的 928 點驗證 RMSE 選參，測試標籤僅用於評分。</p></section>"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    chosen = []
    for ax, model in zip(axes, ["XGB", "LGB"]):
        for i, key in enumerate(features):
            with np.load(TREE / f"{model}_{key}.npz") as d:
                x = np.sort(d["best"])
            chosen.extend(x)
            ax.step(x, 100*np.arange(1,129)/128, where="post", lw=1.6, color=C[i], label=features[key])
        ax.axvline(48, color=C[4], ls="--", label="舊上限 48")
        ax.set(title=names[model], xlabel="驗證最佳輪數", ylabel="累積輸出比例（%）", ylim=(0,104))
        ax.grid()
        ax.legend(fontsize=9, loc="lower right")
    page += '<section>'+image(fig,"rounds","每組 128 個阻抗主成分的停止位置")+'<p>虛線右方代表舊上限無法涵蓋的輪數。曲線以各分量的最佳輪數排序，並非測試集誤差。</p></section>'
    chosen = np.array(chosen)
    page += (f'<section>入選提升樹的 {len(chosen):,} 個輸出中，{sum(chosen>48)} 個超過舊上限 48，'
             f'{sum(chosen==1)} 個在第 1 輪最佳。最大值為 {max(chosen):,} 輪。</section>')
    page += '<section id="noise"><h2>05　雜訊與資料核對</h2>'+audit()+'</section>'
    page += '<section>本結果只涵蓋健康電纜、固定 RLGC 與加性白高斯雜訊。重複使用相同測試家族，尚未驗證其他電纜材料、故障或現場量測。</section></html>'
    (ROOT/"reports/html/phase2.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    report()
