"""Rebuild reports from saved predictions and losses, without retraining models."""
import argparse
from run_all import ROOT, execute
from publish import publish, refresh

# Preserve the arguments of each report step. In particular, the two initial
# learning curves use the same script with different flags.
REPORTS = {
    "01_baseline/test.npz": ["01_baseline/verify.py", "01_baseline/build_report.py"],
    "02_ablation/metrics.csv": ["02_ablation/verify.py", "02_ablation/report.py"],
    "03_snr/metrics.csv": ["03_snr/report.py"],
    "03_snr/mixed/mix_E.npz": ["03_snr/mixed/report.py"],
    "05_feature_fusion/mix_full.npz": ["05_feature_fusion/build.py"],
    "06_model_comparison/LGB_H_db.npz": ["06_model_comparison/evaluate.py", "06_model_comparison/report.py"],
    "11_generalization/summary.csv": ["11_generalization/verify.py"],
    "11_generalization/diagnosis/models.csv": ["11_generalization/check_diagnosis.py"],
    "11_generalization/two_port.csv": ["11_generalization/two_port.py"],
    "12_learning_curve/loss.npz": ["12_learning_curve/report.py"],
    "12_learning_curve/extended/loss.npz": ["12_learning_curve/report.py --extended"],
    "12_learning_curve/extended2400/loss.npz": ["12_learning_curve/report2400.py"],
    "12_learning_curve/extended3000/sensitivity.npz": ["12_learning_curve/report3000.py"],
    "12_learning_curve/extended3600/stage_3600.npz": ["12_learning_curve/report3600.py"],
    "13_length_pilot/predictions.npz": ["13_length_pilot/verify.py"],
    "14_fair_comparison/val_LS_A.npy": ["14_fair_comparison/report.py"],
    "15_band_mechanism/loss.npz": ["15_band_mechanism/analyze.py", "15_band_mechanism/check.py",
                                   "15_band_mechanism/verify_physics.py", "15_band_mechanism/render_reports.py"],
    "phase_transfer/v1/complete.json": ["phase_transfer/verify.py", "phase_transfer/report.py"],
    "channel_blend/v1/verified.json": ["channel_blend/report.py"],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print available steps without writing files")
    args = parser.parse_args()
    results = ROOT / "results"
    for file, steps in REPORTS.items():
        if (results / file).is_file():
            execute(steps, args.plan)
    if args.plan:
        print("Plan refresh HTML summaries, research progress (MD + HTML) and catalogue")
    elif (results / "06_model_comparison/report_data.json").is_file():
        publish()
    else:
        refresh()
