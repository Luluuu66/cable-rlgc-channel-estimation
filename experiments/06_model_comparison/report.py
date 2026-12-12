"""Generate a standalone Chinese model comparison, using the earlier glossary."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from prepare import ROOT, OUT
from html import escape
import json

terms = [
    ("隨機森林（Random Forest，RF）", "每棵樹用重抽的訓練樣本和隨機候選欄位分割資料，最後將多棵樹的預測取平均。本次一棵樹同時輸出 128 個分數。"),
    ("梯度提升（Gradient Boosting）", "後一輪根據目前預測的錯誤調整模型。這次用平方誤差，逐輪加入小型回歸樹，每次只採用部分修正。"),
    ("XGBoost（XGB）", "Extreme Gradient Boosting。這次用直方圖方式搜尋切分點，讓樹逐層生長。"),
    ("LightGBM（LGB）", "Light Gradient Boosting Machine。優先分裂能讓目標函數改善較多的葉節點。本次限制深度和葉節點數。"),
    ("迭代輪數與樹數", "RF 的數字是森林中樹的總數。XGB、LGB 的數字是每個輸出分數的提升輪數，各有 128 個獨立回歸器，輪數相同不代表運算量相同。"),
    (
        "輸入 PCA 與輸出 PCA",
        "PCA 是主成分分析。輸入 PCA 把對數幅值壓成八個特徵，只有 P2 組使用。輸出 PCA 則將訓練阻抗轉成 128 個分數供樹模型預測，最後還原 928 個複數頻點。",
    ),
    ("投影誤差下限", "直接把測試真值投影到訓練資料得到的 128 維空間，再還原到原頻譜。它只衡量這個輸出空間的限制，不是可部署的模型或所有模型的理論下限。"),
    ("LS-SVM 128 維對照", "將前次 LS-SVM 的預測投影到與樹模型相同的阻抗空間。共用核參數且含截距的線性輸出解可先投影再回歸。沿用原核參數，不另外調參。"),
    ("合併 RMSE", "七個 SNR 的所有複數誤差平方合併後取平均再開根號。七種 SNR 的樣本數相同，因此各占七分之一。"),
    ("分頻段統計", "將 928 點的通道對數幅值依頻率分成四段，每段取平均值與母體標準差，共八維。"),
    ("混合 SNR", "訓練集同時包含 0、5、10、15、20、25、30 dB 的觀測，所有測試強度共用同一個模型。"),
]
for line in (paths.TERMS).read_text(encoding="utf-8-sig").splitlines():
    if line and not line.startswith(("#", "MATLAB", "懲罰因子", "Ridge", "平均阻抗基準")):
        terms.append(line.replace("|Z|", "∣Z∣").split("|", 1))
glossary = "".join(f"<div><b>{escape(t)}</b><br>{escape(d)}</div>" for t, d in terms)
page = (ROOT / "template.html").read_text(encoding="utf-8-sig")
data = (OUT / "report_data.json").read_text(encoding="utf8")
(paths.HTML / "傳統機器學習比較.html").write_text(
    page.replace("<!--terms-->", glossary).replace("/*data*/null", data), encoding="utf8"
)
