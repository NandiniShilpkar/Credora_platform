from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "credora_model_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "final_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)
df["application_date"] = pd.to_datetime(
    df["application_date"], errors="coerce"
)

groups = df["customer_id"]

# First: reserve 20% of customers for final testing
split1 = GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=2026
)

train_val_idx, test_idx = next(
    split1.split(df, df["loan_default"], groups)
)

train_val = df.iloc[train_val_idx].copy()
test = df.iloc[test_idx].copy()

# Second: divide remaining 80% into 60% train and 20% validation
split2 = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=2027
)

train_idx, val_idx = next(
    split2.split(
        train_val,
        train_val["loan_default"],
        train_val["customer_id"]
    )
)

train = train_val.iloc[train_idx].copy()
validation = train_val.iloc[val_idx].copy()

# Check customer separation
train_customers = set(train["customer_id"])
val_customers = set(validation["customer_id"])
test_customers = set(test["customer_id"])

assert not train_customers.intersection(val_customers)
assert not train_customers.intersection(test_customers)
assert not val_customers.intersection(test_customers)

# Save datasets
train.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test.to_csv(OUTPUT_DIR / "final_test.csv", index=False)

print("=" * 60)
print("CREDORA FINANCE - FRESH EVALUATION SPLIT")
print("=" * 60)

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("FINAL TEST", test)
]:
    print(f"\n{name}")
    print("Applications:", len(part))
    print("Customers:", part["customer_id"].nunique())
    print("Default rate:", round(part["loan_default"].mean() * 100, 2), "%")
    print("Date range:",
          part["application_date"].min(),
          "to",
          part["application_date"].max())

print("\nCustomer overlap: 0")
print("Files saved to:", OUTPUT_DIR)
print("\nFRESH EVALUATION SPLIT COMPLETED!")
