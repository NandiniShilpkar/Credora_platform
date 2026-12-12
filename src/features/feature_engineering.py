import pandas as pd
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = PROJECT_ROOT / "src" / "analysis"

sys.path.insert(0, str(ANALYSIS_DIR))

from connect_database import dataframes

print("=" * 65)
print("CREDORA FINANCE - FEATURE ENGINEERING")
print("=" * 65)

# Load source tables
applications = dataframes["loan_applications"].copy()
customers = dataframes["customers"].copy()

# Parse dates
applications["application_date"] = pd.to_datetime(
    applications["application_date"], errors="coerce"
)
customers["date_of_birth"] = pd.to_datetime(
    customers["date_of_birth"], errors="coerce"
)

# Keep only applications with known default outcomes
df = applications.loc[
    applications["disbursed_flag"].eq(1)
    & applications["loan_default"].notna()
].copy()

print("\nLabelled applications:", len(df))

# Join only date of birth for age calculation
df = df.merge(
    customers[["customer_id", "date_of_birth"]],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Calculate age as it was on the application date
dob = df["date_of_birth"]
app_date = df["application_date"]

age = app_date.dt.year - dob.dt.year

birthday_not_reached = (
    (app_date.dt.month < dob.dt.month)
    | (
        (app_date.dt.month == dob.dt.month)
        & (app_date.dt.day < dob.dt.day)
    )
)

df["age_at_application"] = (
    age - birthday_not_reached.astype("float")
).where(dob.notna() & app_date.notna())

# Select application-time features only
feature_columns = [
    "age_at_application",
    "applicant_monthly_income",
    "existing_emi",
    "loan_type",
    "loan_purpose",
    "requested_amount",
    "loan_term_months"
]

# Keep identifiers and date for auditing and grouped splitting
model_data = df[
    [
        "application_id",
        "customer_id",
        "application_date"
    ] + feature_columns + ["loan_default"]
].copy()

model_data["loan_default"] = model_data["loan_default"].astype(int)

# Create output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Save modelling dataset
output_file = output_dir / "credora_model_dataset.csv"
model_data.to_csv(output_file, index=False)

# Feature quality report
quality_report = pd.DataFrame({
    "data_type": model_data.dtypes.astype(str),
    "missing_count": model_data.isnull().sum(),
    "missing_percentage": (
        model_data.isnull().mean() * 100
    ).round(2),
    "unique_values": model_data.nunique()
})

quality_file = output_dir / "feature_quality_report.csv"
quality_report.to_csv(quality_file)

# Print summary
print("\nMODELLING DATASET SHAPE")
print(model_data.shape)

print("\nFEATURE COLUMNS")
print(feature_columns)

print("\nMISSING VALUES")
print(quality_report.to_string())

print("\nTARGET DISTRIBUTION")
print(model_data["loan_default"].value_counts())

print("\nCUSTOMER GROUP INFORMATION")
print("Unique customers:", model_data["customer_id"].nunique())
print("Repeated applications:",
      len(model_data) - model_data["customer_id"].nunique())

print("\nAPPLICATION DATE RANGE")
print(model_data["application_date"].min())
print(model_data["application_date"].max())

print("\nSAVED FILES")
print(output_file.resolve())
print(quality_file.resolve())

print("\nFEATURE ENGINEERING COMPLETED!")
