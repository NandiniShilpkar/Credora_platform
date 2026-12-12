from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    brier_score_loss
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "final_evaluation"
REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "logistic_regression"
THRESHOLD = 0.45

print("=" * 65)
print("CREDORA FINANCE - FINAL TEST EVALUATION")
print("=" * 65)

# Load final test labels only now, after model and threshold selection
test = pd.read_csv(DATA_DIR / "final_test.csv")

predictions_file = (
    REPORT_DIR / f"{MODEL_NAME}_final_test_predictions.csv"
)

predictions_df = pd.read_csv(predictions_file)

# Confirm prediction rows match the final test rows
if not test["application_id"].equals(
    predictions_df["application_id"]
):
    raise ValueError(
        "Application IDs do not match. Check prediction alignment."
    )

y_true = test["loan_default"].astype(int)
probabilities = predictions_df["default_probability"]

# Apply threshold selected using validation data
y_pred = (probabilities >= THRESHOLD).astype(int)

# Calculate final test metrics
tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

metrics = {
    "model": MODEL_NAME,
    "threshold": THRESHOLD,
    "test_applications": len(test),
    "test_default_rate": y_true.mean(),
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(
        y_true, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_true, y_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_true, y_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_true, probabilities),
    "pr_auc": average_precision_score(y_true, probabilities),
    "brier_score": brier_score_loss(y_true, probabilities),
    "true_negatives": tn,
    "false_positives": fp,
    "false_negatives": fn,
    "true_positives": tp
}

print("\nFINAL TEST METRICS")
print("-" * 65)

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nCONFUSION MATRIX")
print("[[TN, FP],")
print(" [FN, TP]]")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Non-default", "Default"],
        zero_division=0
    )
)

# Save final metrics
metrics_file = REPORT_DIR / "final_test_metrics.csv"

pd.DataFrame([metrics]).to_csv(
    metrics_file,
    index=False
)

# Save application-level predictions for audit
audit = test[
    [
        "application_id",
        "customer_id",
        "application_date",
        "loan_default"
    ]
].copy()

audit["default_probability"] = probabilities.values
audit["predicted_default"] = y_pred.values
audit["threshold"] = THRESHOLD

audit.to_csv(
    REPORT_DIR / "final_test_audit_predictions.csv",
    index=False
)

print("\nSaved metrics:", metrics_file)
print(
    "Saved audit predictions:",
    REPORT_DIR / "final_test_audit_predictions.csv"
)

print("\nFINAL TEST EVALUATION COMPLETED!")
