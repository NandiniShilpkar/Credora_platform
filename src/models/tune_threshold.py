from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CREDORA FINANCE - THRESHOLD TUNING")
print("=" * 65)

# Load original training data and metadata
X_train = joblib.load(DATA_DIR / "X_train.joblib")
y_train = joblib.load(DATA_DIR / "y_train.joblib")

train_metadata = pd.read_csv(
    DATA_DIR / "train_metadata.csv"
)

groups = train_metadata["customer_id"]

# Create customer-grouped validation split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

subtrain_idx, validation_idx = next(
    splitter.split(X_train, y_train, groups=groups)
)

X_subtrain = X_train[subtrain_idx]
X_validation = X_train[validation_idx]

y_subtrain = y_train.iloc[subtrain_idx]
y_validation = y_train.iloc[validation_idx]

groups_subtrain = groups.iloc[subtrain_idx]
groups_validation = groups.iloc[validation_idx]

overlap = set(groups_subtrain).intersection(
    set(groups_validation)
)

if overlap:
    raise ValueError("Customer leakage detected!")

print("\nSubtraining applications:", len(y_subtrain))
print("Validation applications:", len(y_validation))
print("Subtraining customers:", groups_subtrain.nunique())
print("Validation customers:", groups_validation.nunique())
print("Customer overlap:", len(overlap))

# Define candidate models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70
]

results = []

for name, model in models.items():

    print("\n" + "-" * 65)
    print("Training:", name)

    model.fit(X_subtrain, y_subtrain)

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    roc_auc = roc_auc_score(
        y_validation,
        probabilities
    )

    pr_auc = average_precision_score(
        y_validation,
        probabilities
    )

    print("Validation ROC-AUC:", round(roc_auc, 4))
    print("Validation PR-AUC:", round(pr_auc, 4))

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({
            "model": name,
            "threshold": threshold,
            "precision": precision_score(
                y_validation,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_validation,
                predictions,
                zero_division=0
            ),
            "f1_score": f1_score(
                y_validation,
                predictions,
                zero_division=0
            ),
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc
        })

# Save all threshold results
results_df = pd.DataFrame(results)

output_file = (
    REPORT_DIR / "threshold_tuning_results.csv"
)

results_df.to_csv(output_file, index=False)

# Display comparison
print("\n" + "=" * 65)
print("THRESHOLD COMPARISON")
print("=" * 65)

for name in models:

    print("\nMODEL:", name)

    model_results = results_df[
        results_df["model"] == name
    ]

    print(
        model_results[
            [
                "threshold",
                "precision",
                "recall",
                "f1_score",
                "false_positives",
                "false_negatives"
            ]
        ].round(3).to_string(index=False)
    )

print("\nResults saved to:")
print(output_file)

print("\nTHRESHOLD TUNING COMPLETED!")
