from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

print("=" * 65)
print("CREDORA FINANCE - DATA PREPARATION")
print("=" * 65)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "credora_model_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load engineered dataset
df = pd.read_csv(INPUT_FILE)

print("\nDataset shape:", df.shape)

# Metadata and target
metadata_columns = [
    "application_id",
    "customer_id",
    "application_date"
]
target_column = "loan_default"

# Candidate predictors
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

X = df[feature_columns].copy()
y = df[target_column].astype(int).copy()
groups = df["customer_id"].copy()

# Grouped train/test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

# Confirm no customer overlap
overlap = set(groups_train).intersection(set(groups_test))

if overlap:
    raise ValueError("Customer leakage detected!")

# Preprocessing pipelines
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

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Save prepared datasets
joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.joblib"
)

joblib.dump(
    numeric_features,
    MODEL_DIR / "numeric_features.joblib"
)

joblib.dump(
    categorical_features,
    MODEL_DIR / "categorical_features.joblib"
)

joblib.dump(
    X_train_processed,
    OUTPUT_DIR / "X_train.joblib"
)

joblib.dump(
    X_test_processed,
    OUTPUT_DIR / "X_test.joblib"
)

joblib.dump(y_train, OUTPUT_DIR / "y_train.joblib")
joblib.dump(y_test, OUTPUT_DIR / "y_test.joblib")

# Save split metadata for auditing
train_metadata = df.iloc[train_idx][metadata_columns + [target_column]]
test_metadata = df.iloc[test_idx][metadata_columns + [target_column]]

train_metadata.to_csv(
    OUTPUT_DIR / "train_metadata.csv",
    index=False
)

test_metadata.to_csv(
    OUTPUT_DIR / "test_metadata.csv",
    index=False
)

# Display results
print("\nTRAINING DATA SHAPE:", X_train_processed.shape)
print("TEST DATA SHAPE:", X_test_processed.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTEST TARGET DISTRIBUTION:")
print(y_test.value_counts())

print("\nTRAINING CUSTOMERS:", groups_train.nunique())
print("TEST CUSTOMERS:", groups_test.nunique())

print("\nCUSTOMER OVERLAP:", len(overlap))

print("\nDEFAULT RATE - TRAIN:", round(y_train.mean() * 100, 2), "%")
print("DEFAULT RATE - TEST:", round(y_test.mean() * 100, 2), "%")

print("\nDATA PREPARATION COMPLETED!")
print("Prepared files saved in:", OUTPUT_DIR)
print("Preprocessing files saved in:", MODEL_DIR)
