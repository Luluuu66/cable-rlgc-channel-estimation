"""Frozen LS-SVM diagnostics and family-level training interventions."""
import csv
import numpy as np
from physics import out, names, snrs, cfg, read, rms, rows, line, save, paths, f
from src.training import mixed
from src.features.statistical import band_stats
from scipy.linalg import solve


def real(h):
    return np.concatenate([h.real, h.imag], axis=-1)


def features(h):
    h = h.reshape(-1, len(rows))
    return real(h), band_stats(20 * np.log10(np.maximum(abs(h), 1e-12)))


def scaler(x):
    sd = x.std(0)
    mu = x.mean(0)
    assert sd.min() > 0
    return lambda u: (u - mu) / sd / np.sqrt(len(sd))


def fit(x, y):
    d = mixed.squared_distances(x, x)
    np.fill_diagonal(d, 0)
    k, col = mixed.centered(d, cfg["width"])
    k.flat[:: len(k) + 1] += cfg["lam"]
    coeff = solve(k, np.tile(np.eye(len(y)), (len(snrs), 1)), assume_a="pos")
    mean = y.mean(0)
    # QR of real differences spans all affine predictions, even ill-conditioned ones.
    basis = np.linalg.qr(real(y[1:] - y[0]).T, mode="reduced")[0]

    def predict(u, z):
        d = mixed.squared_distances(u, x)
        w = mixed.centered(d, cfg["width"], col)[0] @ coeff
        pred = mean + w @ (y - mean)
        offset = real(z - mean)
        residual = offset - (offset @ basis) @ basis.T
        floor = np.linalg.norm(residual) / np.sqrt(z.size)
        shift = real(pred - mean)
        assert rms(shift - (shift @ basis) @ basis.T) < 1e-8
        return pred.reshape(-1, len(z), len(rows)), floor, d

    return predict


def noise_replay(h0, observed, new):
    # Equal-power QPSK on every active tone: Parseval gives exact noise scaling.
    scale = np.linalg.norm(new, axis=1) / np.linalg.norm(h0, axis=1)
    return new[:, rows] + (observed - h0[:, rows]) * scale[None, :, None]


def main():
    a, tr, _, te, y, h, _, _ = mixed.data()
    with (paths.HEALTHY / "samples.csv").open(encoding="utf-8-sig") as file:
        samples = list(csv.DictReader(file))
    h = (h[:, : len(rows)] + 1j * h[:, len(rows) :]).reshape(len(snrs), len(y), -1)[
        :, tr
    ]
    np.testing.assert_array_equal(a["freq_hz"], f[rows])
    length, R = [
        np.array([float(samples[i][key]) for i in tr])
        for key in ("length_m", "load_ohm")
    ]
    h0, z0, *_ = line(length, R, 0)
    np.testing.assert_allclose(z0[:, rows], y[tr], rtol=0, atol=1e-9)
    fam = a["family_id"][tr]
    groups = np.unique(fam)
    assert len(groups) == 210 and not np.intersect1d(groups, a["family_id"][te]).size
    tests = {}
    for name in names:
        d, hc, z, *_ = read(name)
        np.testing.assert_array_equal(d["ids"], a["sample_id"][te])
        observed = d["H"].T
        if name == "control":
            base_h, base_obs = hc, observed
        replay = noise_replay(base_h, base_obs, hc)
        print(name, "max H replay error", abs(replay - observed).max(), flush=True)
        np.testing.assert_allclose(replay, observed, atol=1e-11, rtol=0)
        tests[name] = (features(np.concatenate([observed, hc[None, :, rows]])), z)
    raw, stats = map(scaler, features(h))

    def design(pair, raw_only):
        u, v = pair
        return raw(u) if raw_only else np.c_[raw(u), stats(v)] / np.sqrt(2)

    data = {"original": (h, y[tr]), "raw": (h, y[tr])}
    for name in names[1:]:
        new_length = 400 + (length - 500) / 5 if name == "short" else length
        new_h, new_z, *_ = line(
            new_length, R, 0 if name == "short" else cfg["reactance_ohm"]
        )
        data[name] = (noise_replay(h0, h, new_h), new_z[:, rows])

    # Paired RC counterfactual: change H alone, Z alone, or both, at fixed R and length.
    cross = []
    for input_case in ("original", "RC"):
        x = design(features(data[input_case][0]), False)
        for target in ("original", "RC"):
            predict = fit(x, data[target][1])
            z = tests["control" if target == "original" else target][1]
            for observed in ("control", "RC"):
                u = design(tests[observed][0], False)
                p, floor, _ = predict(u, z)
                cross.append(
                    dict(
                        train_H=input_case,
                        train_Z=target,
                        test_H=observed,
                        test_Z=target,
                        rmse=rms(p[:-1] - z),
                        relative=100 * rms(p[:-1] - z) / rms(z),
                        clean=rms(p[-1] - z),
                        floor=floor,
                        inside=np.sqrt(rms(p[:-1] - z) ** 2 - floor ** 2),
                    )
                )
    save("rc_cross", cross)
    results, families = [], []
    test_groups, ix = np.unique(a["family_id"][te], return_inverse=True)
    assert np.all(np.bincount(ix) == 2)
    for kind in data:
        for seed in [0] if kind in ("original", "raw") else [1, 2, 3]:
            train_h, train_z = h.copy(), y[tr].copy()
            if seed:
                mask = np.isin(
                    fam, np.random.default_rng(seed).permutation(groups)[:105]
                )
                train_h[:, mask] = data[kind][0][:, mask]
                train_z[mask] = data[kind][1][mask]
            x = design(features(train_h), kind == "raw")
            predict = fit(x, train_z)
            for name, (pair, z) in tests.items():
                p, floor, d = predict(design(pair, kind == "raw"), z)
                pred, clean = p[:-1], p[-1]
                err = rms(pred - z)
                if kind == "original":
                    ref = np.load(out.parent / (name + ".npz"))["pred"]
                    np.testing.assert_allclose(pred, ref, rtol=0, atol=1e-6)
                nearest = d[-len(z) :].argmin(1)
                near_d = np.sqrt(d[-len(z) :].min(1))
                inv = np.load(out / (name + "_inverse.npz"))["pred"][:-1]
                results.append(
                    dict(
                        train=kind,
                        seed=seed,
                        test=name,
                        rmse=err,
                        clean=rms(clean - z),
                        floor=floor,
                        floor_share=(floor / err) ** 2,
                        inside=np.sqrt(err ** 2 - floor ** 2),
                        mean_baseline=rms(z - train_z.mean(0)),
                        nearest_median=np.median(near_d),
                        kernel_median=np.median(
                            np.exp(-(near_d ** 2) / (2 * cfg["width"] ** 2))
                        ),
                        nearest_Z=rms(train_z[nearest % len(train_z)] - z),
                        physics=rms(inv - z),
                    )
                )
                per = (abs(pred - z) ** 2).mean((0, 2))
                for i, g in enumerate(test_groups):
                    families.append(
                        dict(
                            train=kind,
                            seed=seed,
                            test=name,
                            family=g,
                            mse=per[ix == i].mean(),
                        )
                    )
            print(kind, seed, [round(b["rmse"], 4) for b in results[-3:]], flush=True)
    save("models", results)
    save("paired", families)
    stats_rows = []
    for name in names:

        def losses(kind):
            return (
                np.array(
                    [
                        b["mse"]
                        for b in families
                        if b["test"] == name and b["train"] == kind
                    ]
                )
                .reshape(-1, 45)
                .mean(0)
            )

        base = losses("original")
        draw = np.random.default_rng(cfg["bootstrap_seed"]).integers(
            45, size=(cfg["bootstrap_draws"], 45)
        )
        for kind in data:
            loss = losses(kind)
            delta = np.sqrt(loss[draw].mean(1)) - np.sqrt(base[draw].mean(1))
            lo, hi = np.percentile(delta, [2.5, 97.5])
            stats_rows.append(
                dict(
                    test=name,
                    train=kind,
                    rmse=np.sqrt(loss.mean()),
                    change=np.sqrt(loss.mean()) - np.sqrt(base.mean()),
                    lo=lo,
                    hi=hi,
                    improved=sum(loss < base),
                )
            )
    save("interventions", stats_rows)


if __name__ == "__main__":
    main()
