"""Run Python experiments in fresh processes. Use the active cable-ml interpreter."""
import argparse
import os
import re
from pathlib import Path
import subprocess
import sys
from time import perf_counter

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
DEFAULT_STAGES = tuple(STAGES)
# Opt in explicitly. These stages read separate simulation bundles and do
# not change the original six-report workflow or generate MATLAB data.
STAGES.update({
    "generalization": ["11_generalization/run.py", "11_generalization/verify.py"],
    "two_port": ["11_generalization/two_port.py"],
    "diagnosis": ["11_generalization/physics.py", "11_generalization/diagnose.py",
                  "11_generalization/check_diagnosis.py"],
    "curve600": ["12_learning_curve/curve.py", "12_learning_curve/report.py"],
    "curve1200": ["12_learning_curve/metadata.py", "12_learning_curve/continue_curve.py",
                  "12_learning_curve/check_endpoint.py", "12_learning_curve/report.py --extended"],
    "curve2400": ["12_learning_curve/curve2400.py", "12_learning_curve/report2400.py"],
    "curve3000": ["12_learning_curve/curve3000.py 2700", "12_learning_curve/curve3000.py 3000",
                  "12_learning_curve/curve3000.py 3000 --sensitivity", "12_learning_curve/report3000.py"],
    "coverage": ["11_generalization/coverage.py"],
    "pilot": ["13_length_pilot/run.py", "13_length_pilot/verify.py"],
})


def experiment_steps(name):
    """Allow an explicitly requested new numbered experiment to publish itself."""
    if name in STAGES:
        return STAGES[name]
    if not re.fullmatch(r"\d{2,}_[\w-]+", name):
        return None
    folder = ROOT / "experiments" / name
    if not all((folder / file).is_file() for file in ("run.py", "report.py")):
        return None
    return [f"{name}/{file}" for file in ("run.py", "verify.py", "report.py") if (folder / file).is_file()]


def execute(steps, dry_run=False):
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="2",
    )
    for cmd in steps:
        script, *args = cmd.split()
        print("Plan" if dry_run else "Running", cmd, flush=True)
        if dry_run:
            continue
        started = perf_counter()
        subprocess.run(
            [sys.executable, "-B", "-u", ROOT / "experiments" / script, *args],
            cwd=ROOT,
            env=env,
            check=True,
        )
        print(f"Finished {cmd} in {perf_counter()-started:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="List steps without writing results")
    parser.add_argument("stages", nargs="*", help=", ".join(STAGES))
    args = parser.parse_args()
    stages = args.stages or DEFAULT_STAGES
    for name in stages:
        if not experiment_steps(name):
            parser.error("unknown stage " + name)
    for name in stages:
        execute(experiment_steps(name), args.plan)
        if args.plan:
            print("Plan refresh HTML reports, research progress (MD + HTML) and catalogue after", name)
            continue
        from publish import publish, refresh

        if name not in STAGES and not (ROOT / "reports/html" / (name+".html")).is_file():
            raise FileNotFoundError(f"Missing reports/html/{name}.html after report.py")
        if name == "compare":
            publish(completed=name)
        else:
            refresh(completed=name)
