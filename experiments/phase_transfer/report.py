"""Generate standalone browser tables and a Markdown snapshot from verified scores."""
import csv
import json
import os
from pathlib import Path
import sys
import simulation as s
from prepare import OUT

NAMES = {"R": "純電阻", "low": "低電阻", "high": "高電阻",
         "RC": "串聯 RC", "RL": "串聯 RL"}


def read(path):
    with path.open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    for row in rows:
        for k in row:
            if k not in ("arm", "group", "load", "length") and row[k] != "":
                row[k] = float(row[k])
    return rows


def interval(r, key, major):
    prefix = "adjusted_" if major else ""
    a, b = r[prefix+"lo_"+key], r[prefix+"hi_"+key]
    return f"{r['gain_'+key]:+.3f} [{a:+.3f}, {b:+.3f}]"


def decision(row):
    if min(row["adjusted_lo_E"], row["adjusted_lo_H2"]) > 0:
        return "兩項比較均支持平均改善"
    if row["adjusted_lo_E"] > 0 and row["adjusted_hi_H2"] < 0:
        return "補償優於原版，H² 的誤差更低"
    if min(row["adjusted_hi_E"], row["adjusted_hi_H2"]) < 0:
        return "至少一項對照有明確優勢"
    return "尚無法確定同時勝過兩項對照"


def interpretation(index, cells, rotations):
    """Descriptive comparisons from the existing scores, with no model changes."""
    bounds = ["400-500", "900-1000", "1000-1100"]
    external = [r for r in cells if r["length"] in bounds]
    def winning_snr(arm, band):
        wins = [int(r["snr"]) for r in external
                if r["arm"] == arm and r["length"] == band and r["load"] == "R"
                and r["P"] < min(r["E"], r["H2"])]
        return "、".join(map(str, wins)) or "無"
    lines = [
        "## 哪些條件值得用相位補償", "",
        "**純電阻下的適用範圍**　下表只看 25–100 Ω 純電阻，列出補償 RMSE 同時低於兩個對照的測試 SNR。"
        "每列比較 0、5、10、15、20、25、30 dB，格子共用樣本，屬探索性結果。"
        "未測的 SNR 不能由表內直接認定為有效。", "",
        "| 外推線長 | 固定 20 dB 訓練，勝出 SNR（dB） | 逐 SNR 重訓與選參，勝出 SNR（dB） |",
        "|---|---|---|",
    ]
    for band in bounds:
        lines.append(f"| {band} m | {winning_snr('fixed20', band)} | {winning_snr('matched', band)} |")
    near = next(r for r in rotations if r["length"] == "900-1000")
    lines += [
        "", f"在 C1，兩倍補償 {near['k2']:.3f} Ω，一倍 {near['k1']:.3f} Ω，"
        f"反向兩倍 {near['k_minus2']:.3f} Ω。"
        "這組對照支持相位方向與倍數的重要性。擴大外推距離或降低 SNR 後，要重新看與 H² 的差距。", "",
        "**改一個條件，結果會如何變化**　下表固定用 20 dB 訓練，狀況以 C1 為起點。"
        "數值皆為 Ω，最右欄為 H² 減補償的逐項 95% 配對區間，未作多重校正。", "",
        "| 狀況 | 線長（m） | 負載 | SNR（dB） | 原版 | 補償 | H² | 對 H² 改善與區間 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    by_key = {(r["length"], r["load"], int(r["snr"])): r for r in external if r["arm"] == "fixed20"}
    for name, length, load, snr in [
            ("C1", "900-1000", "R", 20), ("短線", "400-500", "R", 20),
            ("更長線", "1000-1100", "R", 20), ("較強雜訊", "900-1000", "R", 10),
            ("強雜訊", "900-1000", "R", 0), ("低阻", "900-1000", "low", 20),
            ("高阻", "900-1000", "high", 20), ("電容", "900-1000", "RC", 20),
            ("電感", "900-1000", "RL", 20)]:
        r = by_key[length, load, snr]
        lines.append(f"| {name} | {length} | {NAMES[load]} | {snr} | {r['E']:.3f} | "
                     f"{r['P']:.3f} | {r['H2']:.3f} | {interval(r, 'H2', False)} |")
    lines += [
        "", "**對比原版與 H² 的勝出格數**　範圍外共有 105 格，包含三個線長區間。"
        "每個數字都是補償的 RMSE 較低的格數。RC 與 RL 分別由相同電阻串接理想元件。", "",
        "| 訓練 | 勝原版 | 勝 H² | 同時勝兩者 | RC 中勝 H² | RL 中勝 H² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, label in [("fixed20", "固定 20 dB"), ("matched", "逐 SNR")]:
        part = [r for r in external if r["arm"] == arm]
        win = [r for r in part if r["P"] < r["H2"]]
        lines.append(f"| {label} | {sum(r['P']<r['E'] for r in part)}/105 | {len(win)}/105 | "
                     f"{sum(r['P']<r['E'] for r in win)}/105 | "
                     f"{sum(r['load']=='RC' for r in win)}/21 | {sum(r['load']=='RL' for r in win)}/21 |")
    matched = index["matched", "C2"]
    plain = index["matched", "outside_R"]
    low = index["matched", "outside_low_load"]
    no_low = [r for r in external if r["arm"] == "matched" and r["load"] != "low"]
    pooled = {k: (sum(r[k]**2 for r in no_low)/len(no_low))**.5 for k in s.METHOD}
    lines += [
        "", "### 為什麼逐 SNR 重訓後合併結果會翻轉", "",
        f"逐 SNR 重訓和選參後，C2 相對 H² 的改善量為 {interval(matched, 'H2', False)} Ω。"
        f"但分開看五批訓練，只有 {matched['fit_wins_H2']:.0f}/5 批勝出，"
        f"範圍從 {matched['min_gain_H2']:+.3f} 到 {matched['max_gain_H2']:+.3f} Ω。"
        "配對區間只重抽測試組，因此不能拿它保證下次重新訓練還會勝出。", "",
        f"**事後檢查負載權重。** 逐 SNR 方案在 15–25 Ω 低電阻組相對 H² 改善 "
        f"{low['gain_H2']:.3f} Ω。若僅用另外四類負載的 84 格合併平方誤差，"
        f"補償為 {pooled['P']:.3f} Ω，H² 為 {pooled['H2']:.3f} Ω。"
        "這表示整體排序依賴負載組成。這項事後分析只用來解釋平均值，原來的 C2 保留全部 105 格。", "",
        f"若只看 25–100 Ω 純電阻，逐 SNR 的三個外推區間合併後，補償 {plain['P']:.3f} Ω，"
        f"H² {plain['H2']:.3f} Ω，五批中 {plain['fit_wins_H2']:.0f} 批改善。"
        "較值得繼續驗證的是純電阻、短線及接近訓練上界的長線。"
        "遇到額外串聯電抗，這批資料的 H² 表現較穩定。", "",
        "**下一個可驗證問題**　可固定參數單獨改變訓練 SNR，再固定訓練 SNR 單獨改變選參方式，"
        "比較兩種因素各自的影響。若要依輸入選擇方法，決策只能使用部署時能取得的通道或估計 SNR，"
        "應以另一批未看過的資料驗證，避免用已知線長或負載事後挑贏家。", "",
    ]
    return lines


def markdown(rows, cells, rotations, out):
    index = {(r["arm"], r["group"]): r for r in rows}
    lines = [
        "# XLPE 電纜入口阻抗估計｜相位補償與跨線長泛化",
        "",
        "目的為驗證只用通道相位補償輸出，能否在新線長、負載及不同接收訊噪比下，"
        "比原四頻帶 LS-SVM 及逐頻 H² 複數回歸降低阻抗估計誤差。",
        "",
        "[互動比較](../../reports/html/phase_transfer.html) · "
        "[事前規格](../../experiments/phase_transfer/protocol.md) · "
        "[重跑及檢核](../../experiments/phase_transfer/README.md) · "
        "[完整 350 格](../../results/phase_transfer/v1/cells.csv) · "
        "[分組統計](../../results/phase_transfer/v1/summary.csv) · "
        "[每批訓練](../../results/phase_transfer/v1/fits.csv)",
        "",
        "## 主要判斷",
        "",
    ]
    for key, label in [("C1", "相鄰長線重驗"), ("C2", "跨範圍合併")]:
        r = index["fixed20", key]
        lines.append(f"- **{label}**　{decision(r)}。相位補償 RMSE {r['P']:.4f} Ω，"
                     f"原版 {r['E']:.4f} Ω，H² {r['H2']:.4f} Ω。"
                     f"補償對原版勝 {r['fit_wins_E']:.0f}/5 次，對 H² 勝 {r['fit_wins_H2']:.0f}/5 次。")
    lines += [
        "",
        "C1 沿用先導所關注的 900 至未滿 1,000 m、純電阻、20 dB。C2 等權合併訓練範圍外的 "
        "400–500、900–1,000、1,000–1,100 m，三個區間、五種負載、七級 SNR 共 105 格。"
        "C1 包含在 C2 內，兩者並非獨立試驗。",
        "",
        "主分析均以 20 dB 訓練，兩個核模型固定原先導參數。"
        "下表為**對照 RMSE 減相位補償 RMSE**，正值有利補償。"
        "四項預定比較各報 Bonferroni 校正後 98.75% 配對區間。單位 Ω。",
        "",
        "| 場景 | 對照 | 改善量與區間 | 補償勝出組數 | 重訓改善範圍 |",
        "|---|---|---:|---:|---:|",
    ]
    for key in ("C1", "C2"):
        r = index["fixed20", key]
        for method, label in [("E", "原版"), ("H2", "H²")]:
            lines.append(f"| {key} | {label} | {interval(r, method, True)} | "
                         f"{r['wins_'+method]:.0f}/180 | "
                         f"{r['min_gain_'+method]:+.3f} 至 {r['max_gain_'+method]:+.3f} |")
    lines += ["", "各場景先合併平方誤差再開根號，勝出組數則逐一判斷 180 組。"
              "平方誤差對少數大偏差較敏感。下表的尾端是對每組先合併全部指定條件和五次重訓，再計算組間第 95 百分位。", "",
              "| 場景 | 原版 P95（Ω） | 相位補償 P95（Ω） | H² P95（Ω） |",
              "|---|---:|---:|---:|"]
    for key in ("C1", "C2"):
        r = index["fixed20", key]
        lines.append(f"| {key} | {r['p95_E']:.3f} | {r['p95_P']:.3f} | {r['p95_H2']:.3f} |")
    c1 = index["fixed20", "C1"]
    lines += ["", f"C1 的平均 RMSE 相對原版減少 {100*c1['gain_E']/c1['E']:.1f}%，"
              f"相對 H² 減少 {100*c1['gain_H2']/c1['H2']:.1f}%。"
              f"對 H² 的逐組勝出比例為 {100*c1['wins_H2']/s.BLOCKS:.1f}%。"
              "平均誤差及尾端誤差都有下降，個別測試組仍可能由 H² 勝出。", ""]
    lines += interpretation(index, cells, rotations)
    lines += [
        "## 兩倍相位可以補什麼", "",
        "把單程傳播寫成 p = exp(−γℓ)，負載反射係數寫成 Γ，特性阻抗為 Zc。"
        "這次傳輸線模型給出 Zin − Zc = 2Zc Γp² / (1 − Γp²)。"
        "因此往返反射項含兩倍傳播相位，而通道 H 的主傳播項只走單程。"
        "原版 LS-SVM 直接回歸複數阻抗，補償版先從每個頻點扣除訓練平均 b，"
        "把 (Zin − b) 乘 exp(−2j arg H)，在預測後用當下量到的 H 轉回並加回 b。", "",
        "逐頻 H² 回歸也保留兩倍相位，並保留通道幅度平方。"
        "補償能否超過它，是判斷非線性模型有沒有額外價值的關鍵。"
        "但 b 不必等於 Zc，量到的 H 還含負載相位、多重反射與雜訊。"
        "因此兩倍相角只近似抵消線長影響，無法直接推論任意負載都會受益。",
        "", "## 分層比較", "",
              "以下均為探索性結果。三個模型欄位為複數 RMSE，越小越好。改善欄附逐項 95% 配對區間，"
              "沒有對全部子群同時校正。線長右界均不含。"]
    for arm, title in [("fixed20", "固定 20 dB 訓練"), ("matched", "各 SNR 重新訓練及選參")]:
        lines += ["", "### "+title, ""]
        selected = [c for c in cells if c["arm"] == arm and int(c["length"].split("-")[0]) in (400, 900, 1000)]
        n = sum(c["P"] < min(c["E"], c["H2"]) for c in selected)
        lines += [f"在 105 個範圍外條件中，補償組同時低於兩個對照的點估計有 {n} 格。"
                  "各格共享測試組，格數不能當成獨立檢定或部署成功機率。", ""]
        sections = [
            ("純電阻，合併七級 SNR", [(f"{a}–{b} m", f"R_{a}-{b}") for a, b in s.LENGTH]),
            ("三個外推區間，依負載合併七級 SNR",
             [(NAMES[k], f"outside_{k}_load") for k in s.LOAD]),
            ("三個外推區間，依 SNR 合併五種負載",
             [(f"{snr} dB", f"outside_{snr}dB") for snr in s.SNR]),
            ("兩個預定場景與範圍內參考", [("C1", "C1"), ("C2", "C2"),
                                        ("範圍內，全部負載與 SNR", "inside_all")])]
        for name, groups in sections:
            lines += ["**"+name+"**", "", "| 條件 | 原版 | 補償 | H² | 相對原版改善（Ω） | 相對 H² 改善（Ω） |",
                      "|---|---:|---:|---:|---:|---:|"]
            for label, g in groups:
                r = index[arm, g]
                lines.append(f"| {label} | {r['E']:.3f} | {r['P']:.3f} | {r['H2']:.3f} | "
                             f"{interval(r, 'E', False)} | {interval(r, 'H2', False)} |")
            lines.append("")
    lines += [
        "## 相位倍數對照", "",
        "固定 20 dB 訓練與測試、純電阻，僅改變目標相位旋轉倍數。反號是方向對照。"
        "即使兩倍優於一倍及反號，也未單獨證明所有效果都來自單一路徑反射。", "",
        "| 線長（m） | 不補償 | 一倍 | 兩倍 | 反向兩倍 | H² |", "|---|---:|---:|---:|---:|---:|"]
    for r in rotations:
        lines.append(f"| {r['length']} | {r['k0']:.3f} | {r['k1']:.3f} | {r['k2']:.3f} | "
                     f"{r['k_minus2']:.3f} | {r['H2']:.3f} |")
    lines += [
        "", "## 實驗設計與解讀限制", "",
        "1. 五批各 210 個訓練與 45 個驗證線長，每條兩個純電阻。訓練和驗證範圍 500 至未滿 900 m。"
        "測試共 180 組，每組有五個區間各一條線、兩個負載分位數，跨五類負載和七級雜訊重複使用。"
        "共有 900 個獨立抽取的測試線長、9,000 個線長負載條件、63,000 筆觀測。"
        "五次訓練共用測試組，先平均 MSE，沒有平均模型預測。",
        "2. 健康 v2、50 Ω 訊源、32 個 OFDM 符號、1–30 MHz。以 1,857 個正頻導頻的能量"
        "換算平均 LS 觀測的高斯雜訊，取 928 個複數頻點。各條件保持相同指定接收 SNR，長線未模擬固定底噪。"
        "詳見[解析模擬](../../experiments/phase_transfer/simulation.py)與[完整 FFT 檢查](../../experiments/phase_transfer/prepare.py)。",
        "3. 純電阻 25–100 Ω，低、高電阻分別 15–25 和 100–110 Ω。串聯 RC、RL 在 10 MHz 的電抗"
        "分別為 −25、+25 Ω，對應約 637 pF、398 nH。RC 和 RL 共用純電阻組的電阻值，"
        "只代表這兩種理想元件，不能概括任意複數負載。",
        "4. 固定 20 dB 使用先導核寬 1、正則化 1e−6。逐 SNR 分析讓原版及相位補償分別以"
        "獨立驗證資料選取 77 組參數之一。H² 在每個頻點用訓練資料估計複數截距及斜率。"
        "逐 SNR 方案知道訊噪比，同時改了選參與訓練雜訊，兩個影響不能分開歸因。",
        "5. 每次重抽完整測試組 10,000 次，區間條件於這五個已訓練模型，沒有涵蓋全部可能的訓練集變異。"
        "未提供工程容許誤差，不宣告實用達標。沒有跨材料、同步偏差或實體電纜的確認性證據。",
        "", "[選參封存](../../results/phase_transfer/v1/locked.json) · "
        "[核對結果](../../results/phase_transfer/v1/verified.json) · "
        "[新測試樣本](../../results/phase_transfer/v1/test.csv)",
    ]
    if (out/"replay_RC_10dB.npz").exists():
        lines += ["", "[重建範例（NPZ，約 27 MB）](../../results/phase_transfer/v1/replay_RC_10dB.npz)"
                  "保留第 2 批、900–1,000 m、串聯 RC、10 dB 逐 SNR 重訓後的通道、真值和三種方法預測。"
                  "共 360 筆，每筆 928 點。匯出時已逐一核對三種方法的完整雙精度預測雜湊。"]
    return "\n".join(lines)+"\n"


def relative(path, document):
    return Path(os.path.relpath(path, start=document.parent)).as_posix()


def generate(out, md, html):
    proof = json.loads((out/"verified.json").read_text())
    assert all(s.sha(out/k) == v for k, v in proof["evaluated_files"].items())
    data = {name:read(out/(name+".csv")) for name in ("summary", "cells", "rotation")}
    md.parent.mkdir(parents=True, exist_ok=True)
    html.parent.mkdir(parents=True, exist_ok=True)
    report = markdown(data["summary"], data["cells"], data["rotation"], out)
    report = report.replace("../../results/phase_transfer/v1", relative(out, md))
    report = report.replace("../../experiments/phase_transfer", relative(s.HERE, md))
    report = report.replace("../../reports/html/phase_transfer.html", relative(html, md))
    body = (s.HERE/"dashboard.html").read_text(encoding="utf8")
    body = body.replace("../../results/phase_transfer/v1", relative(out, html))
    body = body.replace("../../experiments/phase_transfer", relative(s.HERE, html))
    body = body.replace("../../docs/experiment_log/phase_transfer.md", relative(md, html))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    assert body.count("__DATA__") == 1 and len(data["cells"]) == 350
    md.write_text(report, encoding="utf8")
    html.write_text(body.replace("__DATA__", payload), encoding="utf8")
    print(md, html, sep="\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate(OUT, s.ROOT/"docs/experiment_log/phase_transfer.md",
                 s.ROOT/"reports/html/phase_transfer.html")
        sys.path.insert(0, str(s.ROOT))
        from scripts.publish import catalogue
        catalogue()
    else:
        generate(*map(Path, sys.argv[1:]))
