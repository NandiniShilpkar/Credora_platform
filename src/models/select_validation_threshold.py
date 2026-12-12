from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"

thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70
]

all_results = []

for model_name in ["logistic_regression", "random_forest"]:

    file_path = (
        REPORT_DIR / f"{model_name}_validation_predictions.csv"
    )

    df = pd.read_csv(file_path)

    y_true = df["loan_default"].astype(int)
    probabilities = df["default_probability"]

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        all_results.append({
            "model": model_name,
            "threshold": threshold,
            "precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_true, predictions, zero_division=0
            ),
            "specificity": tn / (tn + fp) if (tn + fp) else 0,
            "balanced_accuracy": balanced_accuracy_score(
                y_true, predictions
            ),
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp
        })

results = pd.DataFrame(all_results)

output_file = REPORT_DIR / "validation_threshold_comparison.csv"
results.to_csv(output_file, index=False)

print("=" * 65)
print("CREDORA FINANCE - VALIDATION THRESHOLD SELECTION")
print("=" * 65)

for model_name in ["logistic_regression", "random_forest"]:

    print("\nMODEL:", model_name.upper())

    subset = results[results["model"] == model_name]

    print(
        subset[
            [
                "threshold",
                "precision",
                "recall",
                "f1_score",
                "specificity",
                "false_positives",
                "false_negatives"
            ]
        ].round(3).to_string(index=False)
    )

    best = subset.loc[subset["f1_score"].idxmax()]

    print("\nBest F1 threshold:", best["threshold"])
    print("Best F1:", round(best["f1_score"], 4))

print("\nSaved:", output_file)
print("\nVALIDATION THRESHOLD ANALYSIS COMPLETED!")
