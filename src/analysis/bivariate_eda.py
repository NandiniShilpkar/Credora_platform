import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from connect_database import dataframes

output_dir = Path("reports/bivariate")
output_dir.mkdir(parents=True, exist_ok=True)

# Keep only labelled applications
apps = dataframes["loan_applications"].copy()
apps = apps.dropna(subset=["loan_default"]).copy()
apps["loan_default"] = apps["loan_default"].astype(int)

# Join customer information
customers = dataframes["customers"].copy()

df = apps.merge(
    customers[["customer_id", "age", "annual_income", "employment_type"]],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Define analysis groups
df["income_group"] = pd.cut(
    df["annual_income"],
    bins=[0, 300000, 500000, 800000, 1200000, float("inf")],
    labels=["Below 3L", "3L-5L", "5L-8L", "8L-12L", "12L+"]
)

df["loan_amount_group"] = pd.cut(
    df["requested_amount"],
    bins=[0, 500000, 1000000, 2500000, 5000000, float("inf")],
    labels=["Below 5L", "5L-10L", "10L-25L", "25L-50L", "50L+"]
)

df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 24, 34, 44, 54, float("inf")],
    labels=["Below 25", "25-34", "35-44", "45-54", "55+"]
)

df["interest_group"] = pd.cut(
    df["interest_rate"],
    bins=[0, 10, 12, 14, 16, 18, float("inf")],
    labels=["Below 10%", "10-12%", "12-14%", "14-16%", "16-18%", "18%+"],
    right=False
)

features = {
    "loan_type": "Default Rate by Loan Type",
    "loan_purpose": "Default Rate by Loan Purpose",
    "employment_type": "Default Rate by Employment Type",
    "income_group": "Default Rate by Annual Income",
    "loan_amount_group": "Default Rate by Requested Loan Amount",
    "loan_term_months": "Default Rate by Loan Term",
    "interest_group": "Default Rate by Interest Rate",
    "age_group": "Default Rate by Customer Age"
}

summary_tables = {}

for column, title in features.items():

    summary = (
        df.groupby(column, observed=True)
        .agg(
            applications=("loan_default", "size"),
            defaults=("loan_default", "sum"),
            default_rate=("loan_default", "mean")
        )
        .reset_index()
    )

    summary["default_rate"] = summary["default_rate"] * 100
    summary_tables[column] = summary

    print("\n" + "=" * 65)
    print(title.upper())
    print("=" * 65)
    print(summary.round(2).to_string(index=False))

    # Plot default rates
    plt.figure(figsize=(10, 6))

    labels = summary[column].astype(str)

    plt.bar(labels, summary["default_rate"])
    plt.title(title)
    plt.xlabel(column.replace("_", " ").title())
    plt.ylabel("Default Rate (%)")
    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, max(50, summary["default_rate"].max() + 5))

    plt.tight_layout()

    filename = f"default_rate_by_{column}.png"
    plt.savefig(output_dir / filename, dpi=150)
    plt.close()

# Save all numerical summaries
with pd.ExcelWriter(output_dir / "bivariate_eda_summary.xlsx") as writer:
    for column, summary in summary_tables.items():
        summary.to_excel(writer, sheet_name=column[:31], index=False)

print("\n" + "=" * 65)
print("BIVARIATE EDA COMPLETED!")
print("Charts and Excel report saved to:", output_dir.resolve())
