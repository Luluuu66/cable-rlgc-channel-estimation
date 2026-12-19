"""Verify the 2 x 300 draws against MATLAB and publish round-trip metadata."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

base = Path(__file__).resolve().parents[2] / "datasets/healthy"
old, new = base/"v2_600_32sym", base/"v2_1200_32sym"
def read(folder):
    with (folder/"samples.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

rows = read(new)
orig = read(old)
u = np.random.RandomState(20261005).rand(2,3,300)
lengths = np.repeat(500 + 500*u[:,0,:].ravel(),2)
loads = 25 + 75*u[:,1:,:].transpose(0,2,1).ravel()
measured = loadmat(new/"data_20.mat",variable_names=["measured"])["measured"].ravel()
for key,values in zip(("length_m","load_ohm","measured_rx_snr_db"),(lengths,loads,measured)):
    np.testing.assert_array_equal(values[:600],[float(row[key]) for row in orig])
    np.testing.assert_allclose(values,[float(row[key]) for row in rows],rtol=6e-15,atol=0)
    for row,v in zip(rows,values):
        row[key] = format(v,".17g")
assert rows[:600]==orig
split = json.loads((old/"split.json").read_text())
split["assignments"].extend(dict(family_id=i,split="train") for i in range(301,601))
assert [r["split"] for r in rows]==[r["split"] for r in split["assignments"] for _ in range(2)]
(new/"split.json").write_text(json.dumps(split,indent=2))
with (new/"samples.csv").open("w",newline="",encoding="utf8") as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
assert read(new)==rows
print("Verified 1200 rows, including original 600 exact records")

