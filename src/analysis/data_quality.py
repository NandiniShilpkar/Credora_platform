import pandas as pd
from connect_database import dataframes

print("=" * 65)
print("CREDORA FINANCE - DATA QUALITY ANALYSIS")
print("=" * 65)

for table_name, df in dataframes.items():

    print(f"\n\n{'=' * 65}")
    print(f"TABLE: {table_name.upper()}")
    print("=" * 65)

    print("\n1. DATASET SHAPE")
    print(df.shape)

    print("\n2. DATA TYPES")
    print(df.dtypes)

    print("\n3. MISSING VALUES")
    missing = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": (df.isnull().mean() * 100).round(2)
    })
    print(missing[missing["Missing_Count"] > 0])

    print("\n4. DUPLICATE RECORDS")
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\n5. UNIQUE VALUES")
    print(df.nunique())

    print("\n6. NUMERICAL SUMMARY")
    print(df.describe().T)

    print("\n7. CATEGORICAL SUMMARY")
    print(df.describe(include="object").T)

applications = dataframes["loan_applications"]

print("\n\n" + "=" * 65)
print("LOAN DEFAULT TARGET DISTRIBUTION")
print("=" * 65)

print("\nTarget counts:")
print(applications["loan_default"].value_counts(dropna=False))

print("\nTarget percentages:")
print(
    applications["loan_default"]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)

print("\nDATA QUALITY ANALYSIS COMPLETED!")

