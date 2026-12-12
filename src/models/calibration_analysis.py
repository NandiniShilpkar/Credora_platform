from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "calibration"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_DIR / "calibration_check_predictions.csv"
df = pd.read_csv(INPUT_FILE)

y = df["loan_default"].astype(int)
original = df["original_probability"]
calibrated = df["calibrated_probability"]

# Calculate reliability curves
original_fraction, original_mean = calibration_curve(
    y, original, n_bins=8, strategy="quantile"
)

cal_fraction, cal_mean = calibration_curve(
    y, calibrated, n_bins=8, strategy="quantile"
)

# Plot
plt.figure(figsize=(9, 7))

plt.plot(
    original_mean,
    original_fraction,
    marker="o",
    label="Original probabilities"
)

plt.plot(
    cal_mean,
    cal_fraction,
    marker="s",
    label="Calibrated probabilities"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

plt.xlabel("Mean predicted default probability")
plt.ylabel("Observed default frequency")
plt.title("Credora Finance - Calibration Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

chart_file = OUTPUT_DIR / "calibration_curve.png"
plt.savefig(chart_file, dpi=300)
plt.close()

# Create probability-bin report
df["probability_bin"] = pd.qcut(
    df["calibrated_probability"],
    q=8,
    duplicates="drop"
)

bin_report = df.groupby(
    "probability_bin",
    observed=True
).agg(
    applications=("loan_default", "size"),
    observed_default_rate=("loan_default", "mean"),
    average_original_probability=("original_probability", "mean"),
    average_calibrated_probability=("calibrated_probability", "mean")
).reset_index()

bin_report["absolute_calibration_gap"] = (
    bin_report["observed_default_rate"]
    - bin_report["average_calibrated_probability"]
).abs()

bin_report.to_csv(
    OUTPUT_DIR / "calibration_bin_report.csv",
    index=False
)

# Expected calibration error (weighted absolute gap)
ece = (
    bin_report["applications"]
    / len(df)
    * bin_report["absolute_calibration_gap"]
).sum()

print("=" * 65)
print("CREDORA FINANCE - CALIBRATION ANALYSIS")
print("=" * 65)

print("\nCalibration-check applications:", len(df))
print("Observed default rate:", round(y.mean(), 4))
print("Original Brier score:", round(brier_score_loss(y, original), 4))
print("Calibrated Brier score:", round(brier_score_loss(y, calibrated), 4))
print("Expected calibration error:", round(ece, 4))

print("\nCALIBRATION BIN REPORT")
print(bin_report.to_string(index=False))

print("\nSaved calibration curve:", chart_file)
print("Saved bin report:", OUTPUT_DIR / "calibration_bin_report.csv")

print("\nCALIBRATION ANALYSIS COMPLETED!")
