"""Reproducible end-to-end CSV pipeline for the Credora Finance project."""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "final"
REPORT_DIR = ROOT / "reports" / "final_evaluation"
RANDOM_STATE = 42


def make_synthetic_demo_data() -> None:
    """Create a clearly synthetic fallback only when raw data is not supplied."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    customer_ids = [f"CUST{i:06d}" for i in range(100001, 105001)]
    cities = ["Mumbai", "Delhi", "Bengaluru", "Pune", "Hyderabad", "Chennai",
              "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Surat", "Indore",
              "Bhopal", "Nagpur", "Coimbatore", "Chandigarh", "Mysuru",
              "Patna", "Noida", "Kochi"]
    states = ["Maharashtra", "Delhi", "Karnataka", "Maharashtra", "Telangana",
              "Tamil Nadu", "West Bengal", "Gujarat", "Rajasthan", "Uttar Pradesh",
              "Gujarat", "Madhya Pradesh", "Madhya Pradesh", "Maharashtra",
              "Tamil Nadu", "Chandigarh", "Karnataka", "Bihar", "Uttar Pradesh",
              "Kerala"]

    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "first_name": [f"Customer{i}" for i in range(5000)],
        "last_name": ["Demo"] * 5000,
        "gender": rng.choice(["Male", "Female", "Other"], 5000, p=[0.48, 0.50, 0.02]),
        "date_of_birth": pd.Timestamp("1980-01-01") + pd.to_timedelta(rng.integers(0, 14500, 5000), unit="D"),
        "age": rng.integers(18, 75, 5000),
        "marital_status": rng.choice(["Single", "Married", "Divorced", "Widowed"], 5000),
        "dependents": rng.integers(0, 7, 5000),
        "education": rng.choice(["High School", "Graduate", "Postgraduate", "Doctorate"], 5000),
        "employment_type": rng.choice(["Salaried", "Self-Employed", "Business Owner", "Retired", "Unemployed"], 5000),
        "occupation": rng.choice(["Engineer", "Teacher", "Analyst", "Trader", "Consultant", "Manager"], 5000),
        "annual_income": rng.integers(120000, 1800000, 5000),
        "city": rng.choice(cities, 5000),
        "state": np.resize(states, 5000),
        "residence_type": rng.choice(["Owned", "Rented", "Mortgaged", "Family Owned"], 5000),
        "years_at_residence": rng.integers(0, 31, 5000),
        "email": [f"{customer_id}@example.invalid" for customer_id in customer_ids],
        "phone": [f"90000{n:05d}" for n in range(5000)],
        "kyc_status": rng.choice(["Verified", "Pending", "Rejected"], 5000, p=[0.82, 0.13, 0.05]),
        "customer_since": pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 2500, 5000), unit="D"),
    })
    customers.to_csv(RAW_DIR / "customers.csv", index=False)

    credit_score = np.clip(rng.normal(650, 110, 5000), 300, 900).round().astype(int)
    credit_history = pd.DataFrame({
        "credit_id": [f"CR{i:06d}" for i in range(500001, 505001)],
        "customer_id": customer_ids,
        "as_of_date": pd.Timestamp("2024-06-30"),
        "credit_score": credit_score,
        "num_open_accounts": rng.integers(0, 9, 5000),
        "num_credit_inquiries_6m": rng.integers(0, 8, 5000),
        "credit_utilization_ratio": np.clip(rng.beta(2.2, 2.5, 5000), 0, 1).round(3),
        "num_late_payments_30d": rng.integers(0, 6, 5000),
        "num_late_payments_90d": rng.integers(0, 4, 5000),
        "num_defaults_prior": rng.integers(0, 4, 5000),
        "bankruptcies": rng.integers(0, 3, 5000),
        "total_credit_limit": rng.integers(100000, 3000000, 5000),
        "total_outstanding_debt": rng.integers(0, 2200000, 5000),
        "oldest_account_age_months": rng.integers(12, 241, 5000),
    })
    credit_history.to_csv(RAW_DIR / "credit_history.csv", index=False)

    loan_types = ["Personal", "Home", "Auto", "Education", "Business", "Gold"]
    purposes = ["Debt Consolidation", "Home Purchase", "New Car", "Higher Studies India",
                "Business Expansion", "Gold Loan", "Medical Emergency", "Travel"]
    rows = []
    start = pd.Timestamp("2022-07-01")
    for i in range(7500):
        cid = customer_ids[rng.integers(0, 5000)]
        app_date = start + pd.to_timedelta(rng.integers(0, 730), unit="D")
        monthly_income = rng.integers(15000, 250000)
        amount = rng.integers(50000, 5000000)
        dti = np.clip(rng.gamma(2.2, 0.18) + amount / (monthly_income * 120), 0.05, 3.5)
        customer_index = int(cid[-6:]) - 100001
        bureau_score = credit_score[customer_index] if 0 <= customer_index < 5000 else 650
        bureau_score = credit_score[customer_index] if 0 <= customer_index < 5000 else 650
        approved = (dti < 0.75) and (bureau_score > 420) and rng.random() < 0.72
        disbursed = approved and rng.random() < 0.88
        loan_term = int(rng.choice([12, 24, 36, 48, 60, 84, 120, 180, 240]))
        existing_emi = rng.integers(0, 50000)
        emi_ratio = existing_emi / monthly_income
        logit = (
            -2.1
            + dti * 0.45
            + (amount / (monthly_income * 12)) * 0.12
            + emi_ratio * 0.9
            + (650 - bureau_score) / 180
            + (loan_term - 36) / 240
        )
        default_probability = 1 / (1 + np.exp(-np.clip(logit, -8, 8)))
        default = 1 if disbursed and rng.random() < default_probability else (
            0 if disbursed else np.nan
        )
        status = "Approved" if approved else ("Under Review" if rng.random() < 0.12 else "Rejected")
        disbursed_flag = int(disbursed)
        if status == "Approved" and not disbursed:
            status = "Under Review"
        rows.append({
            "application_id": f"APP{800001 + i}",
            "customer_id": cid,
            "application_date": app_date.strftime("%Y-%m-%d"),
            "loan_type": rng.choice(loan_types),
            "loan_purpose": rng.choice(purposes),
            "requested_amount": amount,
            "loan_term_months": loan_term,
            "interest_rate": round(rng.uniform(7.5, 18.5), 2),
            "applicant_monthly_income": monthly_income,
            "existing_emi": existing_emi,
            "debt_to_income_ratio": round(dti, 3),
            "collateral_flag": int(rng.random() < 0.35),
            "approval_status": status,
            "approved_amount": amount if approved else 0,
            "decision_date": (app_date + pd.to_timedelta(rng.integers(1, 15), unit="D")).strftime("%Y-%m-%d"),
            "disbursed_flag": disbursed_flag,
            "loan_default": default,
        })
    pd.DataFrame(rows).to_csv(RAW_DIR / "loan_applications.csv", index=False)

    tx_rows = []
    for n in range(40079):
        cid = rng.choice(customer_ids)
        tx_type = rng.choice(["Credit", "Debit"], p=[0.42, 0.58])
        category = rng.choice(["Salary", "Shopping", "Utilities", "EMI", "Dining", "Travel", "ATM",
                               "Transfer", "Investment", "Insurance", "Refund"])
        tx_rows.append({
            "transaction_id": f"TXN{n:07d}",
            "customer_id": cid,
            "transaction_date": (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 182), unit="D")).strftime("%Y-%m-%d"),
            "transaction_type": tx_type,
            "category": category,
            "channel": rng.choice(["UPI", "Debit Card", "Credit Card", "Net Banking", "ATM", "Branch"]),
            "amount": round(rng.lognormal(9.2, 1.1), 2),
            "balance_after": round(rng.uniform(-50000, 500000), 2),
        })
    pd.DataFrame(tx_rows).to_csv(RAW_DIR / "transactions.csv", index=False)


def ensure_demo_raw_data() -> None:
    required = [
        "customers.csv",
        "credit_history.csv",
        "loan_applications.csv",
        "transactions.csv",
    ]
    if all((RAW_DIR / name).exists() for name in required):
        return
    print("Raw CSVs not found. Generating deterministic synthetic demo data.")
    make_synthetic_demo_data()
    (ROOT / "data" / "raw" / "README_SYNTHETIC.txt").write_text(
        "This directory contains deterministic synthetic demo data generated for "
        "Credora Finance when no supplied source CSVs are available. "
        "It is not real customer or lending data.",
        encoding="utf-8",
    )


def build_processed_dataset() -> pd.DataFrame:
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    applications = pd.read_csv(RAW_DIR / "loan_applications.csv")
    applications["application_date"] = pd.to_datetime(applications["application_date"], errors="coerce")
    customers["date_of_birth"] = pd.to_datetime(customers["date_of_birth"], errors="coerce")
    labelled = applications.loc[
        applications["disbursed_flag"].eq(1)
        & applications["loan_default"].notna()
    ].copy()
    labelled = labelled.merge(
        customers[["customer_id", "date_of_birth"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    age = labelled["application_date"].dt.year - labelled["date_of_birth"].dt.year
    birthday = (
        (labelled["application_date"].dt.month < labelled["date_of_birth"].dt.month)
        | (
            (labelled["application_date"].dt.month == labelled["date_of_birth"].dt.month)
            & (labelled["application_date"].dt.day < labelled["date_of_birth"].dt.day)
        )
    )
    labelled["age_at_application"] = (age - birthday.astype(int)).where(
        labelled["date_of_birth"].notna()
    )
    columns = [
        "application_id", "customer_id", "application_date", "age_at_application",
        "applicant_monthly_income", "existing_emi", "loan_type", "loan_purpose",
        "requested_amount", "loan_term_months", "loan_default",
    ]
    output = labelled[columns].copy()
    output["loan_default"] = output["loan_default"].astype(int)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(PROCESSED_DIR / "credora_model_dataset.csv", index=False)
    return output


def train_and_evaluate(df: pd.DataFrame) -> dict:
    numeric = [
        "age_at_application", "applicant_monthly_income", "existing_emi",
        "requested_amount", "loan_term_months",
    ]
    categorical = ["loan_type", "loan_purpose"]
    features = numeric + categorical
    X = df[features]
    y = df["loan_default"].astype(int)

    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(split.split(X, y, groups=df["customer_id"]))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    comparison = []
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for name, classifier in candidates.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        comparison.append({"model": name, "roc_auc": auc, "pr_auc": pr_auc})
        joblib.dump(pipe, MODEL_DIR / f"{name}_pipeline.joblib")

    pd.DataFrame(comparison).sort_values("roc_auc", ascending=False).to_csv(
        REPORT_DIR / "final_candidate_comparison.csv", index=False
    )
    champion_name = max(comparison, key=lambda item: item["roc_auc"])["model"]
    champion = joblib.load(MODEL_DIR / f"{champion_name}_pipeline.joblib")
    probabilities = champion.predict_proba(X_test)[:, 1]
    threshold = 0.45
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    metrics = {
        "model": champion_name,
        "threshold": threshold,
        "test_applications": len(y_test),
        "test_default_rate": float(y_test.mean()),
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1_score": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "brier_score": brier_score_loss(y_test, probabilities),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }
    pd.DataFrame([metrics]).to_csv(REPORT_DIR / "final_test_metrics.csv", index=False)

    audit = df.iloc[test_idx][
        ["application_id", "customer_id", "application_date", "loan_default"]
    ].copy()
    audit["default_probability"] = probabilities
    audit["predicted_default"] = predicted
    audit["threshold"] = threshold
    audit.to_csv(REPORT_DIR / "final_test_audit_predictions.csv", index=False)
    audit.to_csv(REPORT_DIR / "final_test_audit_predictions_public.csv", index=False)

    scored = audit[["customer_id", "application_id", "default_probability"]].copy()
    scored["risk_score"] = (scored["default_probability"] * 100).round().astype(int)
    scored["risk_category"] = pd.cut(
        scored["risk_score"],
        bins=[-1, 33, 66, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    scored_dir = ROOT / "data" / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(scored_dir / "scored_customers.csv", index=False)

    return {"champion": champion_name, "metrics": metrics}


def main() -> None:
    ensure_demo_raw_data()
    df = build_processed_dataset()
    result = train_and_evaluate(df)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
