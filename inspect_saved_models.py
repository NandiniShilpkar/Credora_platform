from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent

print("\n========== DATASET SCHEMA ==========")

data_path = ROOT / "data/processed/credora_model_dataset.csv"

if data_path.exists():
    df = pd.read_csv(data_path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nSample data:")
    print(df.head(3).to_string())

print("\n========== FINAL MODEL PIPELINES ==========")

model_files = [
    ROOT / "models/final/logistic_regression_pipeline.joblib",
    ROOT / "models/final/random_forest_pipeline.joblib",
]

for model_path in model_files:

    print(f"\nMODEL: {model_path.name}")

    if not model_path.exists():
        print("File not found")
        continue

    model = joblib.load(model_path)

    print("Type:", type(model))

    if hasattr(model, "named_steps"):
        print("Pipeline steps:", list(model.named_steps.keys()))

        for name, step in model.named_steps.items():
            print(f"  {name}: {type(step)}")

    if hasattr(model, "feature_names_in_"):
        print("Feature names:", model.feature_names_in_.tolist())

    if hasattr(model, "get_feature_names_out"):
        try:
            print("Transformed features:")
            print(model.get_feature_names_out().tolist())
        except Exception:
            pass

print("\n========== CALIBRATOR ==========")

calibrator_path = ROOT / "models/final/platt_calibrator.joblib"

if calibrator_path.exists():
    calibrator = joblib.load(calibrator_path)
    print("Type:", type(calibrator))
    print("Attributes:", [
        attr for attr in dir(calibrator)
        if not attr.startswith("_")
    ])

print("\n========== FEATURE METADATA ==========")

for filename in [
    "feature_columns.joblib",
    "numeric_features.joblib",
    "categorical_features.joblib",
]:

    path = ROOT / "models" / filename

    if path.exists():
        print(f"\n{filename}")
        print(joblib.load(path))

print("\n========== INSPECTION COMPLETE ==========")
