"""Measure just the changed RBF construction on the real 20 dB E design."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.data_loader import load
from src.features.statistical import designs
from src.models.classical.lssvm import WIDTHS, rbf_grid
from src.utils.paths import result


def benchmark(repeats):
    obs, (train, valid, _), _, raw, vmd = load()
    x = designs(obs, raw, vmd["features"], train)["E"]

    def legacy():
        for w in WIDTHS:
            k = np.exp(-cdist(x[train], x[train], "sqeuclidean") / (2*w*w))
            q = np.exp(-cdist(x[valid], x[train], "sqeuclidean") / (2*w*w))
            yield w, k, q

    def cached():
        return rbf_grid(x, train, valid, WIDTHS)

    for left, right in zip(legacy(), cached(), strict=True):
        for a, b in zip(left, right):
            np.testing.assert_array_equal(a, b)

    times = {"legacy": [], "cached": []}
    for i in range(repeats):
        for method in ((legacy, cached) if i%2 == 0 else (cached, legacy)):
            start = perf_counter()
            for _ in method():
                pass
            times[method.__name__].append(perf_counter()-start)
    with (result("benchmarks") / "rbf.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["repeat", "legacy_s", "cached_s"])
        for j, (old, new) in enumerate(zip(*times.values()), 1):
            writer.writerow([j, old, new])
    old, new = map(median, times.values())
    print(f"Verified {len(WIDTHS)} widths. Median of {repeats}: {old:.4f} s -> {new:.4f} s ({old/new:.2f}x)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    count = parser.parse_args().repeats
    if count < 1:
        parser.error("repeats must be positive")
    with threadpool_limits(limits=1):
        benchmark(count)
