from pathlib import Path
import pandas as pd

folders = [
    Path("data/processed"),
    Path("data/final_evaluation"),
    Path("reports/final_evaluation"),
    Path("reports/feature_importance"),
    Path("reports/calibration")
]

for folder in folders:
    if not folder.exists():
        continue

    for file in folder.glob("*.csv"):
        try:
            df = pd.read_csv(file, nrows=3)
            print(f"\n{'='*65}")
            print(f"FILE: {file}")
            print("COLUMNS:", list(df.columns))
            print("SAMPLE:")
            print(df.head(2).to_string(index=False))
        except Exception as e:
            print(f"Could not read {file}: {e}")
