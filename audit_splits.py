from pathlib import Path
import pandas as pd

root = Path("data/final_evaluation")

train = pd.read_csv(root / "train.csv")
validation = pd.read_csv(root / "validation.csv")
test = pd.read_csv(root / "final_test.csv")

datasets = {
    "TRAIN": train,
    "VALIDATION": validation,
    "FINAL TEST": test
}

print("=" * 70)
print("CREDORA FINANCE - SPLIT INTEGRITY AUDIT")
print("=" * 70)

for name, df in datasets.items():
    print(f"\n{name}")
    print("-" * 50)
    print("Applications:", len(df))
    print("Unique customers:", df["customer_id"].nunique())
    print("Default rate:", round(df["loan_default"].mean() * 100, 2), "%")
    print("Date range:", df["application_date"].min(), "to", df["application_date"].max())

train_customers = set(train["customer_id"])
validation_customers = set(validation["customer_id"])
test_customers = set(test["customer_id"])

print("\nCUSTOMER OVERLAP")
print("-" * 50)
print("Train vs Validation:", len(train_customers & validation_customers))
print("Train vs Test:", len(train_customers & test_customers))
print("Validation vs Test:", len(validation_customers & test_customers))

print("\nAPPLICATION ID OVERLAP")
print("-" * 50)
print("Train vs Validation:", len(set(train.application_id) & set(validation.application_id)))
print("Train vs Test:", len(set(train.application_id) & set(test.application_id)))
print("Validation vs Test:", len(set(validation.application_id) & set(test.application_id)))

print("\nAUDIT COMPLETED")
