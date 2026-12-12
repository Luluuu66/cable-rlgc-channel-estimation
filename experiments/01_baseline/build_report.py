"""Build the self-contained first-run report from the saved complex spectra."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
import csv, json
from html import escape
import numpy as np

root = Path(__file__).resolve().parent
out = paths.result("01_baseline")


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


d = np.load(out / "test.npz")
models = ["mean", "ridge", "lssvm", "vmd_lssvm"]
meta = {int(r["sample_id"]): r for r in rows(paths.HEALTHY / "samples.csv")}
ids = d["sample_id"].astype(int)
assert len(set(ids)) == 90 and all(meta[i]["split"] == "test" for i in ids)
groups = np.array([int(meta[i]["family_id"]) for i in ids])
e = np.array([abs(d[k] - d["truth"]) for k in models])
scores = np.sqrt((e ** 2).mean(2))
metrics = rows(out / "metrics.csv")
for k, err in zip(models, e):
    r = next(r for r in metrics if r["split"] == "test" and r["model"] == k)
    np.testing.assert_allclose(
        [
            np.sqrt((err ** 2).mean()),
            err.mean(),
            10 * np.log10((err ** 2).sum() / (abs(d["truth"]) ** 2).sum()),
        ],
        [float(r[key]) for key in ("rmse_ohm", "mae_ohm", "nmse_db")],
    )
fam = []
for g in np.unique(groups):
    ix = np.flatnonzero(groups == g)
    assert len(ix) == 2
    a, b = np.sqrt((scores[2:, ix] ** 2).mean(1))
    fam.append([int(g), 100 * (1 - b / a), *ix.tolist()])
fam.sort(key=lambda x: x[1], reverse=True)
assert len(fam) == 45 and sum(f[1] > 0 for f in fam) == 36
assert (scores[3] < scores[2]).sum() == 66
data = dict(
    ids=ids.tolist(),
    group=groups.tolist(),
    fam=fam,
    metrics=metrics,
    cond=[[round(float(meta[i][k]), 2) for k in ("length_m", "load_ohm")] for i in ids],
    freq=(d["freq_hz"] / 1e6).tolist(),
    scores=scores.tolist(),
    z=[np.stack([d[k].real, d[k].imag], 1).round(6).tolist() for k in ["truth"] + models],
)
page = (root / "report.template.html").read_text(encoding="utf8")
sections = []
for line in paths.TERMS.read_text(encoding="utf-8-sig").splitlines():
    if line.startswith("# "):
        sections.append((line[2:], []))
    elif line:
        name, desc = line.replace("|Z|", "∣Z∣").split("|", 1)
        sections[-1][1].append(f"<div><dt>{escape(name)}</dt><dd>{escape(desc)}</dd></div>")
page = page.replace(
    "<!--terms-->",
    "".join(
        f'<details {"open" if i == 0 else ""}><summary>{title}（{len(entries)}）</summary><dl>{"".join(entries)}</dl></details>'
        for i, (title, entries) in enumerate(sections)
    ),
)
(paths.HTML / "阻抗回歸實驗報告.html").write_text(
    page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"), allow_nan=False)),
    encoding="utf8",
)
