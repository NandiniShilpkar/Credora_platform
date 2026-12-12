from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "feature_importance"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CREDORA FINANCE - FEATURE IMPORTANCE & SHAP")
print("=" * 65)

# Load prepared data
X_train = joblib.load(DATA_DIR / "X_train.joblib")
X_test = joblib.load(DATA_DIR / "X_test.joblib")

# Load trained models
logistic_model = joblib.load(
    MODEL_DIR / "logistic_regression.joblib"
)

random_forest_model = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

# Load preprocessing pipeline
preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.joblib"
)

feature_names = preprocessor.get_feature_names_out()

# Convert data to dense arrays
X_train_array = (
    X_train.toarray()
    if hasattr(X_train, "toarray")
    else np.asarray(X_train)
)

X_test_array = (
    X_test.toarray()
    if hasattr(X_test, "toarray")
    else np.asarray(X_test)
)

# Verify feature dimensions
if len(feature_names) != X_train_array.shape[1]:
    raise ValueError("Feature names and data dimensions do not match!")

# --------------------------------------------------
# 1. LOGISTIC REGRESSION COEFFICIENT IMPORTANCE
# --------------------------------------------------

print("\n1. Logistic Regression feature importance")

coefficients = logistic_model.coef_[0]

logistic_importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "absolute_importance": np.abs(coefficients)
}).sort_values(
    "absolute_importance",
    ascending=False
)

logistic_importance.to_csv(
    OUTPUT_DIR / "logistic_regression_importance.csv",
    index=False
)

plt.figure(figsize=(11, 8))

top_logistic = logistic_importance.head(15).sort_values(
    "absolute_importance"
)

plt.barh(
    top_logistic["feature"],
    top_logistic["absolute_importance"]
)

plt.title("Logistic Regression - Top 15 Features")
plt.xlabel("Absolute coefficient")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "logistic_regression_importance.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 2. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

print("\n2. Random Forest feature importance")

rf_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": random_forest_model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

rf_importance.to_csv(
    OUTPUT_DIR / "random_forest_importance.csv",
    index=False
)

plt.figure(figsize=(11, 8))

top_rf = rf_importance.head(15).sort_values("importance")

plt.barh(
    top_rf["feature"],
    top_rf["importance"]
)

plt.title("Random Forest - Top 15 Features")
plt.xlabel("Feature importance")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "random_forest_importance.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 3. SHAP EXPLANATIONS
# --------------------------------------------------

print("\n3. SHAP analysis")

# Use a manageable sample for explanations
rng = np.random.default_rng(42)

background_size = min(100, len(X_train_array))
explanation_size = min(200, len(X_test_array))

background_indices = rng.choice(
    len(X_train_array),
    size=background_size,
    replace=False
)

explanation_indices = rng.choice(
    len(X_test_array),
    size=explanation_size,
    replace=False
)

background = X_train_array[background_indices]
X_explain = X_test_array[explanation_indices]

def get_positive_class_values(shap_values):

    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    values = np.asarray(shap_values)

    if values.ndim == 3:
        if values.shape[-1] == 2:
            return values[:, :, 1]

        if values.shape[1] == 2:
            return values[:, 1, :]

    return values


def run_shap_analysis(model, model_name, explainer_type):

    print(f"\nRunning SHAP for {model_name}...")

    if explainer_type == "linear":
        explainer = shap.LinearExplainer(
            model,
            background
        )
        explanation = explainer(X_explain)

    else:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X_explain)

    shap_values = get_positive_class_values(
        explanation.values
    )

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"Unexpected SHAP dimensions for {model_name}: "
            f"{shap_values.shape}"
        )

    # Mean absolute SHAP importance
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": np.abs(
            shap_values
        ).mean(axis=0)
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / f"{model_name}_shap_importance.csv",
        index=False
    )

    # SHAP summary plot
    plt.figure()

    shap.summary_plot(
        shap_values,
        X_explain,
        feature_names=feature_names,
        show=False,
        max_display=15
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTop 10 SHAP features:")
    print(importance.head(10).to_string(index=False))


run_shap_analysis(
    logistic_model,
    "logistic_regression",
    "linear"
)

run_shap_analysis(
    random_forest_model,
    "random_forest",
    "tree"
)

# --------------------------------------------------
# 4. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("LOGISTIC REGRESSION - TOP FEATURES")
print("=" * 65)

print(
    logistic_importance.head(10).to_string(index=False)
)

print("\n" + "=" * 65)
print("RANDOM FOREST - TOP FEATURES")
print("=" * 65)

print(
    rf_importance.head(10).to_string(index=False)
)

print("\nAll reports saved in:")
print(OUTPUT_DIR)

print("\nFEATURE IMPORTANCE AND SHAP ANALYSIS COMPLETED!")
