"""Build an offline report using the phase 05 glossary."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from verify import read
from ablation import OUT, ROOT
import json
from html import escape

terms = [
    ("消融實驗（Ablation Study）", "保留相同模型和資料，改變輸入，觀察誤差如何改變。本次每組各自選參，因此比較的是整套流程。"),
    ("H 與原始通道", "H 是估測的通道頻率響應，928 個頻率點各有實部和虛部，合計 1,856 維。"),
    ("分頻段統計特徵", "將 928 個通道對數幅值按頻率切成四段，每段 232 點。平均值描述每段的整體強弱，母體標準差衡量段內起伏。四段共八個數值。"),
    ("家族勝數", "一個家族有兩個不同負載的樣本。合併兩筆的全部頻點計算 RMSE，候選模型低於對照就算一勝。"),
    ("區間跨零", "降幅的信賴區間同時包含改善和退步，現有資料難以判斷哪一組穩定較好。"),
]
for line in (paths.TERMS).read_text(encoding="utf-8-sig").splitlines():
    if line and not line.startswith("#"):
        terms.append(line.replace("|Z|", "∣Z∣").split("|", 1))
glossary = "".join(f"<div><b>{escape(t)}</b><br>{escape(d)}</div>" for t, d in terms)
data = [read(k + ".csv") for k in ("metrics", "paired", "families")]
page = (ROOT / "template.html").read_text(encoding="utf-8-sig")
(paths.HTML / "VMD消融實驗.html").write_text(
    page.replace("<!--terms-->", glossary).replace("/*data*/null", json.dumps(data)),
    encoding="utf8",
)
