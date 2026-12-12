from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
MODEL_DIR = PROJECT_ROOT / "models" / "final"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CREDORA FINANCE - PROBABILITY CALIBRATION")
print("=" * 65)

# Load validation predictions only
input_file = REPORT_DIR / "logistic_regression_validation_predictions.csv"
df = pd.read_csv(input_file)

y = df["loan_default"].astype(int)
probabilities = df["default_probability"].astype(float)
groups = df["customer_id"]

# Split validation customers into calibration and check groups
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

cal_idx, check_idx = next(
    splitter.split(probabilities, y, groups=groups)
)

cal_y = y.iloc[cal_idx]
check_y = y.iloc[check_idx]

cal_prob = probabilities.iloc[cal_idx]
check_prob = probabilities.iloc[check_idx]

cal_groups = groups.iloc[cal_idx]
check_groups = groups.iloc[check_idx]

overlap = set(cal_groups).intersection(set(check_groups))

if overlap:
    raise ValueError("Customer overlap detected!")

print("\nCalibration applications:", len(cal_idx))
print("Calibration-check applications:", len(check_idx))
print("Calibration customers:", cal_groups.nunique())
print("Check customers:", check_groups.nunique())
print("Customer overlap:", len(overlap))

# Convert probabilities to logits for Platt scaling
EPSILON = 1e-6

def to_logit(p):
    p = np.clip(np.asarray(p), EPSILON, 1 - EPSILON)
    return np.log(p / (1 - p)).reshape(-1, 1)

cal_logits = to_logit(cal_prob)
check_logits = to_logit(check_prob)

# Fit sigmoid calibration on calibration group only
calibrator = LogisticRegression(
    C=1e6,
    solver="lbfgs",
    max_iter=2000,
    random_state=42
)

calibrator.fit(cal_logits, cal_y)

# Evaluate on separate calibration-check group
calibrated_prob = calibrator.predict_proba(check_logits)[:, 1]

# Original and calibrated probability metrics
results = {
    "original_brier_score": brier_score_loss(
        check_y, check_prob
    ),
    "calibrated_brier_score": brier_score_loss(
        check_y, calibrated_prob
    ),
    "original_log_loss": log_loss(
        check_y, check_prob, labels=[0, 1]
    ),
    "calibrated_log_loss": log_loss(
        check_y, calibrated_prob, labels=[0, 1]
    )
}

print("\nPROBABILITY CALIBRATION RESULTS")
print("-" * 65)

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

# Save calibrator
joblib.dump(
    calibrator,
    MODEL_DIR / "platt_calibrator.joblib"
)

# Save calibration-check predictions
output = df.iloc[check_idx][
    [
        "application_id",
        "customer_id",
        "application_date",
        "loan_default"
    ]
].copy()

output["original_probability"] = check_prob.values
output["calibrated_probability"] = calibrated_prob

output_file = REPORT_DIR / "calibration_check_predictions.csv"
output.to_csv(output_file, index=False)

# Save metric comparison
metrics_file = REPORT_DIR / "calibration_metrics.csv"
pd.DataFrame([results]).to_csv(metrics_file, index=False)

print("\nSaved calibrator:")
print(MODEL_DIR / "platt_calibrator.joblib")

print("\nSaved calibration predictions:")
print(output_file)

print("\nSaved metrics:")
print(metrics_file)

if results["calibrated_brier_score"] < results["original_brier_score"]:
    print("\nCalibration improved Brier score on the check group.")
else:
    print("\nCalibration did not improve Brier score on the check group.")

print("\nPROBABILITY CALIBRATION COMPLETED!")
