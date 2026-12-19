"""Independent checks using the original saved predictions and paired labels."""
import csv
import numpy as np
from pathlib import Path

base = Path(__file__).resolve().parents[2]/"results/11_generalization"
out = base/"diagnosis"


def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def rms(v):
    return np.sqrt(np.mean(v.real**2+v.imag**2))


control = np.load(base/"control.npz")
records = []
for row in read("models"):
    if row["train"] != "original":
        continue
    name = row["test"]
    data = np.load(base/(name+".npz"))
    np.testing.assert_array_equal(data["ids"],control["ids"])
    pred, z = data["pred"], data["Z"]
    inverse = np.load(out/(name+"_inverse.npz"))["pred"]
    np.testing.assert_allclose(rms(pred-z),float(row["rmse"]),atol=1e-8,rtol=0)
    np.testing.assert_allclose(rms(inverse[:-1]-z),float(row["physics"]))
    assert rms(inverse[-1]-z)<1e-7
    if name == "control":
        continue
    dp, dz = pred-control["pred"], z-control["Z"]
    records.append(dict(test=name,true_shift=rms(dz),pred_shift=rms(dp),
                        projection=np.mean((dp*dz.conj()).real)/rms(dz)**2,
                        control_H_new_Z=rms(control["pred"]-z),
                        new_H_control_Z=rms(pred-control["Z"])))
with (out/"response.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=records[0])
    w.writeheader()
    w.writerows(records)
print(records)
for row in read("interventions"):
    matches = [float(m["rmse"]) for m in read("models")
               if m["train"]==row["train"] and m["test"]==row["test"]]
    np.testing.assert_allclose(rms(np.array(matches)),float(row["rmse"]))
for row in read("rc_cross"):
    if row["train_H"]==row["train_Z"]=="original" and row["test_H"]=="RC":
        np.testing.assert_allclose(float(row["rmse"]),records[-1]["new_H_control_Z"])
print("Diagnosis checks passed.")
