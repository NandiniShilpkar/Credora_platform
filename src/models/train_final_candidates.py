from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "final_evaluation"
MODEL_DIR = PROJECT_ROOT / "models" / "final"
REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CREDORA FINANCE - FINAL CANDIDATE TRAINING")
print("=" * 65)

# Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "final_test.csv")

numeric_features = [
    "age_at_application",
    "applicant_monthly_income",
    "existing_emi",
    "requested_amount",
    "loan_term_months"
]

categorical_features = [
    "loan_type",
    "loan_purpose"
]

feature_columns = numeric_features + categorical_features
target = "loan_default"

X_train = train[feature_columns]
y_train = train[target].astype(int)

X_validation = validation[feature_columns]
y_validation = validation[target].astype(int)

# Do not load or inspect final-test target during model selection.
X_test = test[feature_columns]

print("\nTraining applications:", len(train))
print("Validation applications:", len(validation))
print("Final test applications:", len(test))

# Preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

# Candidate models
models = {
    "logistic_regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

validation_results = []

for name, classifier in models.items():

    print("\n" + "-" * 65)
    print("Training:", name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    # Validation predictions for model selection
    validation_probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    roc_auc = roc_auc_score(
        y_validation,
        validation_probabilities
    )

    pr_auc = average_precision_score(
        y_validation,
        validation_probabilities
    )

    validation_results.append({
        "model": name,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    })

    print("Validation ROC-AUC:", round(roc_auc, 4))
    print("Validation PR-AUC:", round(pr_auc, 4))

    # Save complete fitted pipeline
    joblib.dump(
        pipeline,
        MODEL_DIR / f"{name}_pipeline.joblib"
    )

    # Save validation probabilities and labels
    validation_output = validation[
        [
            "application_id",
            "customer_id",
            "application_date",
            target
        ]
    ].copy()

    validation_output["default_probability"] = (
        validation_probabilities
    )

    validation_output.to_csv(
        REPORT_DIR / f"{name}_validation_predictions.csv",
        index=False
    )

    # Generate final-test probabilities, without reading test labels
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_output = test[
        [
            "application_id",
            "customer_id",
            "application_date"
        ]
    ].copy()

    test_output["default_probability"] = test_probabilities

    test_output.to_csv(
        REPORT_DIR / f"{name}_final_test_predictions.csv",
        index=False
    )

# Save validation comparison
comparison = pd.DataFrame(validation_results).sort_values(
    "roc_auc",
    ascending=False
)

comparison.to_csv(
    REPORT_DIR / "final_candidate_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("VALIDATION MODEL COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nSaved fitted pipelines:", MODEL_DIR)
print("Saved predictions and reports:", REPORT_DIR)

print("\nFinal-test labels were not used for model selection.")
print("FINAL CANDIDATE TRAINING COMPLETED!")
