"""Run Python experiments in fresh processes. Use the active cable-ml interpreter."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "baseline": ["01_baseline/run.py", "01_baseline/verify.py", "01_baseline/build_report.py"],
    "ablation": ["02_ablation/ablation.py", "02_ablation/verify.py", "02_ablation/report.py"],
    "pca": ["04_pca/pca_experiment.py"],
    "snr": ["03_snr/run_snr.py", "03_snr/report.py"],
    "mixed": ["03_snr/mixed/experiment.py mix 20 0 5 10 15 25 30", "03_snr/mixed/report.py verify"],
    "fusion": [
        "05_feature_fusion/fusion.py",
        "05_feature_fusion/build.py verify",
        "05_feature_fusion/build.py",
    ],
    "trees": [
        "06_model_comparison/prepare.py",
        "06_model_comparison/verify.py",
        "06_model_comparison/train.py",
        "06_model_comparison/check_forest.py",
    ],
    "compare": ["06_model_comparison/evaluate.py", "06_model_comparison/report.py"],
}


def execute(steps):
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="2",
    )
    for cmd in steps:
        script, *args = cmd.split()
        print("Running", cmd, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", ROOT / "experiments" / script, *args],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", help=", ".join(STAGES))
    args = parser.parse_args()
    for name in args.stages or STAGES:
        if name not in STAGES:
            parser.error("unknown stage " + name)
        execute(STAGES[name])
    if not args.stages or "compare" in args.stages:
        from publish import publish

        publish()
