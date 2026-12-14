"""Inspect whether added columns were used in the selected forest."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from prepare import OUT, KEYS, np
from sklearn.ensemble import RandomForestRegressor
from prepare import ex
import time, json

rows = []
for k in KEYS[1:]:
    x = np.load(OUT / (k + ".npy"))
    path = OUT / ("RF_" + k + ".npz")
    for _ in range(90):
        if path.exists():
            break
        time.sleep(1)
    d = np.load(path)
    y = np.load(OUT / "targets.npz")["train"]
    f = RandomForestRegressor(
        n_estimators=int(d["best"][0]),
        random_state=paths.config("training")["seed"],
        **json.loads(str(d["params"]))
    )
    f.fit(x[:2940], y)
    np.testing.assert_allclose(f.predict(x[2940:]), d["scores"], rtol=0, atol=1e-10)
    cols = np.concatenate([t.tree_.feature for t in f.estimators_])
    visits = 0
    for t in f.estimators_:
        extra = np.flatnonzero(t.tree_.feature >= 1856)
        if extra.size:
            visits += int(t.decision_path(x[3570:])[:, extra].sum())
    leaves = f.apply(x[3570:])
    if k == "D":
        ref = leaves
    if k == "E":
        print("D vs E different leaf IDs", np.count_nonzero(ref != leaves))
    rows.append(
        dict(
            key=k,
            splits=int((cols >= 0).sum()),
            extra=int((cols >= 1856).sum()),
            test_visits=visits,
        )
    )
    print(rows[-1], flush=True)
ex.save(OUT / "rf_splits.csv", rows)
