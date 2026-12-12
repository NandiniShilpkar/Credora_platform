from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CREDORA FINANCE - MODEL TRAINING")
print("=" * 65)

# Load prepared datasets
X_train = joblib.load(DATA_DIR / "X_train.joblib")
X_test = joblib.load(DATA_DIR / "X_test.joblib")
y_train = joblib.load(DATA_DIR / "y_train.joblib")
y_test = joblib.load(DATA_DIR / "y_test.joblib")

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Define models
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
    ),

    "XGBoost": XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "-" * 65)
    print("Training:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities)
    }

    results.append(metrics)
    trained_models[name] = model

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nMetrics:")
    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    # Save individual model
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(
        model,
        MODEL_DIR / f"{safe_name}.joblib"
    )

# Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
)

results_file = REPORT_DIR / "model_comparison.csv"
results_df.to_csv(results_file, index=False)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))

print("\nSaved model comparison:", results_file)
print("\nMODEL TRAINING COMPLETED!")
