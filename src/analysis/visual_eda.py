import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path
from connect_database import dataframes

# Output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

customers = dataframes["customers"]
applications = dataframes["loan_applications"]
credit = dataframes["credit_history"]
transactions = dataframes["transactions"]

def save_chart(filename):
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")

# 1. Loan default distribution (labelled applications only)
target = applications["loan_default"].dropna()
target_counts = target.value_counts().sort_index()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Non-default (0)", "Default (1)"],
    [target_counts.get(0, 0), target_counts.get(1, 0)]
)
plt.title("Loan Default Distribution")
plt.ylabel("Number of Applications")
save_chart("01_loan_default_distribution.png")

# 2. Customer age distribution
plt.figure(figsize=(8, 5))
plt.hist(customers["age"], bins=20, edgecolor="black")
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
save_chart("02_customer_age_distribution.png")

# 3. Annual income distribution
plt.figure(figsize=(8, 5))
plt.hist(customers["annual_income"], bins=30, edgecolor="black")
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (INR)")
plt.ylabel("Number of Customers")
save_chart("03_annual_income_distribution.png")

# 4. Requested loan amount distribution
plt.figure(figsize=(8, 5))
plt.hist(applications["requested_amount"], bins=30, edgecolor="black")
plt.title("Requested Loan Amount Distribution")
plt.xlabel("Requested Amount (INR)")
plt.ylabel("Number of Applications")
plt.yscale("log")
save_chart("04_requested_amount_distribution.png")

# 5. Interest rate distribution
plt.figure(figsize=(8, 5))
plt.hist(applications["interest_rate"], bins=25, edgecolor="black")
plt.title("Loan Interest Rate Distribution")
plt.xlabel("Interest Rate (%)")
plt.ylabel("Number of Applications")
save_chart("05_interest_rate_distribution.png")

# 6. Loan type distribution
loan_counts = applications["loan_type"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(loan_counts.index, loan_counts.values)
plt.title("Loan Applications by Loan Type")
plt.xlabel("Loan Type")
plt.ylabel("Number of Applications")
plt.xticks(rotation=30, ha="right")
save_chart("06_loan_type_distribution.png")

# 7. Transaction type distribution
transaction_counts = transactions["transaction_type"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(transaction_counts.index, transaction_counts.values)
plt.title("Transaction Type Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
save_chart("07_transaction_type_distribution.png")

print("\nVISUAL EDA COMPLETED!")
print(f"Charts saved in: {output_dir.resolve()}")
