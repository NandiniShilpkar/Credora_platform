
from pathlib import Path
import os
import json
import math
import urllib.request
import urllib.error

import pandas as pd


# ==========================================================
# PROJECT PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/processed/credora_model_dataset.csv"

METRICS_FILE = ROOT / "reports/final_evaluation/final_test_metrics.csv"

COMPARISON_FILE = ROOT / "reports/final_evaluation/final_candidate_comparison.csv"

LOGISTIC_SHAP_FILE = (
    ROOT / "reports/feature_importance/"
    "logistic_regression_shap_importance.csv"
)

RF_SHAP_FILE = (
    ROOT / "reports/feature_importance/"
    "random_forest_shap_importance.csv"
)

CALIBRATION_FILE = (
    ROOT / "reports/calibration/calibration_bin_report.csv"
)


# ==========================================================
# SAFE HELPERS
# ==========================================================

def safe_read_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as exc:
        print(f"Could not read {path}: {exc}")

    return pd.DataFrame()


def safe_number(value):
    try:
        number = float(value)

        if math.isnan(number) or math.isinf(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def format_number(value, decimals=2):
    number = safe_number(value)

    if number is None:
        return "Unavailable"

    return f"{number:,.{decimals}f}"


def format_currency(value):
    number = safe_number(value)

    if number is None:
        return "Unavailable"

    return f"₹{number:,.2f}"


def safe_json(data):
    return json.dumps(
        data,
        indent=2,
        default=str,
        allow_nan=False
    )


def contains_any(text, keywords):
    return any(word in text for word in keywords)


# ==========================================================
# DATA LOADING
# ==========================================================

def load_dataset():
    return safe_read_csv(DATA_FILE)


# ==========================================================
# PORTFOLIO ANALYTICS
# ==========================================================

def get_portfolio_summary(df):

    if df.empty:
        return {}

    df = df.copy()

    summary = {
        "total_applications": int(len(df)),
        "labeled_applications": 0,
        "unlabeled_applications": int(len(df)),
        "default_count": 0,
        "non_default_count": 0,
        "default_rate": None,
        "average_income": None,
        "median_income": None,
        "average_loan_amount": None,
        "median_loan_amount": None,
        "average_existing_emi": None,
        "loan_type_analysis": {},
        "purpose_analysis": {},
    }

    # ------------------------------------------------------
    # TARGET VALIDATION
    # ------------------------------------------------------

    if "loan_default" not in df.columns:
        return summary

    target = pd.to_numeric(
        df["loan_default"],
        errors="coerce"
    )

    # Only accept binary target values.
    labeled_mask = target.isin([0, 1])

    labeled = df.loc[labeled_mask].copy()
    labeled["loan_default"] = target.loc[labeled_mask].astype(int)

    summary["labeled_applications"] = int(len(labeled))

    summary["unlabeled_applications"] = int(
        len(df) - len(labeled)
    )

    summary["default_count"] = int(
        (labeled["loan_default"] == 1).sum()
    )

    summary["non_default_count"] = int(
        (labeled["loan_default"] == 0).sum()
    )

    if not labeled.empty:

        summary["default_rate"] = float(
            labeled["loan_default"].mean()
        )

    # ------------------------------------------------------
    # NUMERIC ANALYTICS
    # ------------------------------------------------------

    numeric_columns = {
        "applicant_monthly_income": (
            "average_income",
            "median_income"
        ),
        "requested_amount": (
            "average_loan_amount",
            "median_loan_amount"
        ),
    }

    for column, output_keys in numeric_columns.items():

        if column in df.columns:

            values = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            average_key, median_key = output_keys

            if values.notna().any():

                summary[average_key] = float(values.mean())

                summary[median_key] = float(values.median())

    if "existing_emi" in df.columns:

        emi = pd.to_numeric(
            df["existing_emi"],
            errors="coerce"
        )

        if emi.notna().any():

            summary["average_existing_emi"] = float(
                emi.mean()
            )

    # ------------------------------------------------------
    # GROUP ANALYSIS
    # ------------------------------------------------------

    def calculate_group_analysis(column):

        if column not in labeled.columns:
            return {}

        grouped = labeled.copy()

        grouped[column] = (
            grouped[column]
            .fillna("Unknown")
            .astype(str)
        )

        result = (
            grouped.groupby(column)
            .agg(
                applications=("loan_default", "count"),
                defaults=("loan_default", "sum"),
                default_rate=("loan_default", "mean")
            )
            .sort_values(
                "default_rate",
                ascending=False
            )
        )

        return result.round(4).to_dict("index")

    summary["loan_type_analysis"] = (
        calculate_group_analysis("loan_type")
    )

    summary["purpose_analysis"] = (
        calculate_group_analysis("loan_purpose")
    )

    return summary


# ==========================================================
# MODEL EVALUATION CONTEXT
# ==========================================================

def get_model_context():

    metrics = safe_read_csv(METRICS_FILE)
    comparison = safe_read_csv(COMPARISON_FILE)
    logistic_shap = safe_read_csv(LOGISTIC_SHAP_FILE)
    rf_shap = safe_read_csv(RF_SHAP_FILE)
    calibration = safe_read_csv(CALIBRATION_FILE)

    return {

        "test_metrics": (
            metrics.to_dict("records")
            if not metrics.empty else []
        ),

        "candidate_comparison": (
            comparison.to_dict("records")
            if not comparison.empty else []
        ),

        "logistic_regression_feature_importance": (
            logistic_shap.head(15).to_dict("records")
            if not logistic_shap.empty else []
        ),

        "random_forest_feature_importance": (
            rf_shap.head(15).to_dict("records")
            if not rf_shap.empty else []
        ),

        "calibration_results": (
            calibration.to_dict("records")
            if not calibration.empty else []
        )
    }


# ==========================================================
# BUILD PROJECT CONTEXT
# ==========================================================

def build_context():

    df = load_dataset()

    portfolio = get_portfolio_summary(df)

    model_context = get_model_context()

    return {

        "project": "Credora Finance",

        "description": (
            "Experimental credit risk analytics "
            "and loan default prediction platform."
        ),

        "dataset_information": {

            "rows": int(len(df)),

            "columns": (
                df.columns.tolist()
                if not df.empty else []
            ),

            "target": "loan_default",

            "target_values": {
                "0": "Non-default",
                "1": "Default"
            }
        },

        "portfolio_analytics": portfolio,

        "model_information": {

            "selected_model": "Logistic Regression",

            "comparison_model": "Random Forest",

            "decision_threshold": 0.45,

            "purpose": (
                "Research and educational analytics. "
                "Not a production lending system."
            )
        },

        "model_evaluation": model_context,

        "known_limitations": [

            "Historical labeled applications may contain selection bias.",

            "The dataset contains historical disbursed applications.",

            "The model has not undergone external validation.",

            "Fairness evaluation has not been completed.",

            "The test split is customer-grouped but not chronological.",

            "Calibration results are experimental.",

            "The model must not be used as the sole basis for lending decisions."
        ]
    }


# ==========================================================
# LOCAL ANALYTICS FALLBACK
# ==========================================================

def local_answer(question, context):

    q = str(question).lower().strip()

    portfolio = context.get("portfolio_analytics", {})

    model = context.get("model_information", {})

    evaluation = context.get("model_evaluation", {})

    dataset = context.get("dataset_information", {})

    # ------------------------------------------------------
    # EMPTY DATASET
    # ------------------------------------------------------

    if not dataset.get("rows", 0):

        return (
            "Credora Finance could not find a usable dataset.\n\n"
            "Please verify that this file exists:\n"
            "`data/processed/credora_model_dataset.csv`"
        )

    # ------------------------------------------------------
    # PORTFOLIO SUMMARY
    # ------------------------------------------------------

    if contains_any(q, [
        "portfolio summary",
        "summarize portfolio",
        "summarise portfolio",
        "loan portfolio",
        "overall portfolio",
        "portfolio overview",
        "give me summary"
    ]):

        return (
            "### Credora Finance — Portfolio Summary\n\n"
            f"**Total applications:** "
            f"{portfolio.get('total_applications', 0):,}\n\n"
            f"**Labeled applications:** "
            f"{portfolio.get('labeled_applications', 0):,}\n\n"
            f"**Unlabeled applications:** "
            f"{portfolio.get('unlabeled_applications', 0):,}\n\n"
            f"**Total defaults:** "
            f"{portfolio.get('default_count', 0):,}\n\n"
            f"**Non-defaults:** "
            f"{portfolio.get('non_default_count', 0):,}\n\n"
            f"**Observed default rate:** "
            f"{format_number((portfolio.get('default_rate') or 0) * 100)}%\n\n"
            f"**Average loan amount:** "
            f"{format_currency(portfolio.get('average_loan_amount'))}\n\n"
            f"**Average monthly income:** "
            f"{format_currency(portfolio.get('average_income'))}\n\n"
            "These statistics describe the available dataset, "
            "not future lending outcomes."
        )

    # ------------------------------------------------------
    # DEFAULT RATE
    # ------------------------------------------------------

    if contains_any(q, [
        "default rate",
        "default percentage",
        "default percent",
        "percentage of default",
        "how many defaults"
    ]):

        rate = portfolio.get("default_rate")

        if rate is None:
            return "The default rate is unavailable."

        return (
            "### Default Rate Analysis\n\n"
            f"**Observed default rate:** {rate * 100:.2f}%\n\n"
            f"**Defaults:** {portfolio.get('default_count', 0):,}\n\n"
            f"**Non-defaults:** "
            f"{portfolio.get('non_default_count', 0):,}\n\n"
            f"**Labeled applications:** "
            f"{portfolio.get('labeled_applications', 0):,}\n\n"
            "The rate is calculated from applications with "
            "valid binary historical labels."
        )

    # ------------------------------------------------------
    # DATASET SIZE
    # ------------------------------------------------------

    if contains_any(q, [
        "dataset size",
        "how many records",
        "how many applications",
        "total applications",
        "number of records",
        "dataset information",
        "dataset overview",
        "how much data"
    ]):

        return (
            "### Dataset Information\n\n"
            f"**Rows:** {dataset.get('rows', 0):,}\n\n"
            f"**Columns:** {len(dataset.get('columns', []))}\n\n"
            f"**Target variable:** `{dataset.get('target')}`\n\n"
            f"**Labeled records:** "
            f"{portfolio.get('labeled_applications', 0):,}\n\n"
            f"**Unlabeled records:** "
            f"{portfolio.get('unlabeled_applications', 0):,}\n\n"
            "**Target encoding:** 0 = Non-default, 1 = Default"
        )

    # ------------------------------------------------------
    # AVERAGE INCOME
    # ------------------------------------------------------

    if contains_any(q, [
        "average income",
        "mean income",
        "monthly income",
        "median income",
        "borrower income"
    ]):

        return (
            "### Applicant Income Analysis\n\n"
            f"**Average monthly income:** "
            f"{format_currency(portfolio.get('average_income'))}\n\n"
            f"**Median monthly income:** "
            f"{format_currency(portfolio.get('median_income'))}\n\n"
            "Calculated from available numeric income records."
        )

    # ------------------------------------------------------
    # LOAN AMOUNT
    # ------------------------------------------------------

    if contains_any(q, [
        "average loan",
        "loan amount",
        "mean loan",
        "median loan",
        "requested amount",
        "loan size"
    ]):

        return (
            "### Loan Amount Analysis\n\n"
            f"**Average requested amount:** "
            f"{format_currency(portfolio.get('average_loan_amount'))}\n\n"
            f"**Median requested amount:** "
            f"{format_currency(portfolio.get('median_loan_amount'))}\n\n"
            "These values describe requested loan amounts "
            "in the processed dataset."
        )

    # ------------------------------------------------------
    # EXISTING EMI
    # ------------------------------------------------------

    if contains_any(q, [
        "existing emi",
        "average emi",
        "monthly emi"
    ]):

        return (
            "### Existing EMI Analysis\n\n"
            f"**Average existing EMI:** "
            f"{format_currency(portfolio.get('average_existing_emi'))}"
        )

    # ------------------------------------------------------
    # LOAN TYPE ANALYSIS
    # ------------------------------------------------------

    if contains_any(q, [
        "loan type",
        "loan categories",
        "compare loans",
        "loan comparison",
        "personal loan",
        "auto loan",
        "gold loan",
        "education loan",
        "home loan",
        "business loan",
        "riskiest loan"
    ]):

        analysis = portfolio.get("loan_type_analysis", {})

        if not analysis:
            return "Loan type analysis is unavailable."

        rows = []

        for loan_type, values in analysis.items():

            rate = safe_number(values.get("default_rate"))

            rate_text = (
                f"{rate * 100:.2f}%"
                if rate is not None else "Unavailable"
            )

            rows.append(
                f"- **{loan_type}**: "
                f"{values.get('applications', 0):,} applications, "
                f"{values.get('defaults', 0):,} defaults, "
                f"default rate {rate_text}"
            )

        return (
            "### Default Rate by Loan Type\n\n"
            + "\n".join(rows)
            + "\n\nThese are historical observations, "
            "not causal relationships or individual risk predictions."
        )

    # ------------------------------------------------------
    # LOAN PURPOSE
    # ------------------------------------------------------

    if contains_any(q, [
        "loan purpose",
        "purpose analysis",
        "purpose of loan",
        "wedding",
        "travel",
        "medical",
        "business expansion"
    ]):

        analysis = portfolio.get("purpose_analysis", {})

        if not analysis:
            return "Loan purpose analysis is unavailable."

        rows = []

        for purpose, values in analysis.items():

            rate = safe_number(values.get("default_rate"))

            rate_text = (
                f"{rate * 100:.2f}%"
                if rate is not None else "Unavailable"
            )

            rows.append(
                f"- **{purpose}**: "
                f"{values.get('applications', 0):,} applications, "
                f"{values.get('defaults', 0):,} defaults, "
                f"default rate {rate_text}"
            )

        return (
            "### Historical Default Rate by Loan Purpose\n\n"
            + "\n".join(rows)
            + "\n\nHistorical differences do not establish causation."
        )

    # ------------------------------------------------------
    # MODEL INFORMATION
    # ------------------------------------------------------

    if contains_any(q, [
        "selected model",
        "which model",
        "model used",
        "algorithm",
        "model information",
        "decision threshold"
    ]):

        return (
            "### Credora Model Configuration\n\n"
            f"**Selected model:** {model.get('selected_model')}\n\n"
            f"**Comparison model:** {model.get('comparison_model')}\n\n"
            f"**Decision threshold:** "
            f"{model.get('decision_threshold')}\n\n"
            f"**Purpose:** {model.get('purpose')}"
        )

    # ------------------------------------------------------
    # MODEL PERFORMANCE
    # ------------------------------------------------------

    if contains_any(q, [
        "model performance",
        "model evaluation",
        "roc",
        "auc",
        "precision",
        "recall",
        "f1 score",
        "accuracy",
        "compare model",
        "model comparison",
        "is model good",
        "production ready"
    ]):

        metrics = evaluation.get("test_metrics", [])

        comparison = evaluation.get("candidate_comparison", [])

        return (
            "### Credora Model Performance\n\n"
            f"**Selected model:** {model.get('selected_model')}\n\n"
            f"**Comparison model:** {model.get('comparison_model')}\n\n"
            f"**Decision threshold:** {model.get('decision_threshold')}\n\n"
            "**Final test metrics:**\n\n"
            + (
                safe_json(metrics)
                if metrics else "No test metrics report found."
            )
            + "\n\n**Candidate comparison:**\n\n"
            + (
                safe_json(comparison)
                if comparison else "No comparison report found."
            )
            + "\n\nThe model is experimental and requires "
            "independent validation, fairness testing, "
            "monitoring and governance before any real-world use."
        )

    
    # ------------------------------------------------------
    # FEATURE IMPORTANCE — PROFESSIONAL PRESENTATION
    # ------------------------------------------------------

    if contains_any(q, [
        "feature importance",
        "important features",
        "shap",
        "explainability",
        "important variables",
        "risk factors",
        "which features"
    ]):

        logistic = evaluation.get(
            "logistic_regression_feature_importance", []
        )

        forest = evaluation.get(
            "random_forest_feature_importance", []
        )

        def format_features(records):

            if not records:
                return "Feature importance report unavailable."

            rows = [
                "| Rank | Feature | Mean Absolute SHAP |",
                "|---:|---|---:|"
            ]

            for index, item in enumerate(records[:10], 1):

                feature = str(
                    item.get("feature", "Unknown")
                )

                feature = feature.replace(
                    "numeric__", ""
                ).replace(
                    "categorical__", ""
                ).replace("_", " ").title()

                value = safe_number(
                    item.get("mean_absolute_shap")
                )

                value_text = (
                    f"{value:.5f}"
                    if value is not None else "N/A"
                )

                rows.append(
                    f"| {index} | {feature} | {value_text} |"
                )

            return "\n".join(rows)

        return (
            "## Model Explainability\n\n"

            "The following features have the largest "
            "average absolute SHAP contributions "
            "in the available model reports.\n\n"

            "### Logistic Regression\n\n"

            + format_features(logistic)

            + "\n\n### Random Forest\n\n"

            + format_features(forest)

            + "\n\n### Key Observations\n\n"

            "**Monthly applicant income**, **requested loan amount**, "
            "**loan term**, and **existing EMI** appear among "
            "the leading features in both models.\n\n"

            "Mean absolute SHAP measures the magnitude of "
            "feature contributions. It does not show whether "
            "a feature increases or decreases default risk, "
            "and it does not establish causation.\n"
        )

    
    # ------------------------------------------------------
    # CALIBRATION
    # ------------------------------------------------------

    if contains_any(q, [
        "calibration",
        "calibrated",
        "brier score",
        "probability reliability"
    ]):

        calibration = evaluation.get(
            "calibration_results", []
        )

        if not calibration:

            return (
                "### Probability Calibration\n\n"
                "**Status:** Calibration report unavailable.\n\n"
                "The Copilot could not find calibration "
                "results in the project context.\n\n"
                "**Expected report:**\n"
                "`reports/calibration/calibration_bins.csv`\n\n"
                "Please verify that the calibration experiment "
                "has been executed and its output saved.\n\n"
                "No calibration metrics are currently available."
            )

        return (
            "### Probability Calibration\n\n"
            + safe_json(calibration)
            + "\n\nCalibration results are experimental "
            "and require independent validation."
        )

    # ------------------------------------------------------
    # LIMITATIONS AND FAIRNESS
    # ------------------------------------------------------

    if contains_any(q, [
        "limitation",
        "limitations",
        "bias",
        "fairness",
        "ethical",
        "responsible",
        "weakness",
        "model problem",
        "model risk"
    ]):

        limitations = context.get("known_limitations", [])

        return (
            "### Model Limitations\n\n"
            + "\n".join(
                f"- {item}" for item in limitations
            )
        )

    # ------------------------------------------------------
    # GENERAL HELP
    # ------------------------------------------------------

    return (
        "I can analyze the actual Credora Finance dataset "
        "and available model reports.\n\n"
        "### Try asking:\n\n"
        "- Summarize the loan portfolio.\n"
        "- What is the default rate?\n"
        "- Compare loan types.\n"
        "- Which loan purpose has the highest default rate?\n"
        "- What is the average loan amount?\n"
        "- What is the average applicant income?\n"
        "- How many applications are labeled?\n"
        "- Explain model performance.\n"
        "- Which features are most important?\n"
        "- Explain calibration results.\n"
        "- What are the model limitations?"
    )


# ==========================================================
# OPTIONAL OPENAI API
# ==========================================================

def ask_openai(question, context):

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None

    model_name = os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini"
    )

    system_prompt = """
You are Credora Finance AI Copilot.

You assist with an experimental credit risk analytics
and loan default prediction research project.

RULES:

1. Use only the supplied project context for factual
   project-specific claims.

2. Never invent metrics, records, statistics or results.

3. If information is unavailable, explicitly say so.

4. Distinguish historical observations from predictions.

5. Explain technical concepts in simple language.

6. Never recommend approving or rejecting an individual loan.

7. Never make automated lending decisions.

8. Never claim that the model is production-ready.

9. Mention relevant limitations when discussing performance.

10. Do not treat correlation as causation.

11. Use clear headings and readable Markdown.

12. The project is experimental and educational.

13. Never return raw JSON unless the user explicitly requests it.

14. Present feature importance as readable Markdown tables.

15. Use concise headings, ranked lists and clear explanations.

16. Do not display large raw code blocks for analytics results.

17. Preserve all original numerical values and units.
"""

    payload = {

        "model": model_name,

        "messages": [

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": (
                    "PROJECT CONTEXT:\n"
                    + json.dumps(
                        context,
                        indent=2,
                        default=str,
                        allow_nan=False
                    )
                    + "\n\nQUESTION:\n"
                    + str(question)
                )
            }
        ],

        "temperature": 0.2

    }

    request = urllib.request.Request(

        "https://api.openai.com/v1/chat/completions",

        data=json.dumps(payload).encode("utf-8"),

        headers={

            "Authorization": f"Bearer {api_key}",

            "Content-Type": "application/json"

        },

        method="POST"

    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=60
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        answer = (
            result.get("choices", [{}])[0]
            .get("message", {})
            .get("content")
        )

        if answer and answer.strip():
            return answer

        return None

    except urllib.error.HTTPError as exc:

        print(
            f"OpenAI API HTTP error: {exc.code}"
        )

        return None

    except Exception as exc:

        print(
            f"OpenAI API connection error: {exc}"
        )

        return None


# ==========================================================
# MAIN ANSWER FUNCTION
# ==========================================================

def generate_answer(question):

    try:

        context = build_context()

        # Try OpenAI first.
        ai_response = ask_openai(
            question,
            context
        )

        if ai_response:
            return ai_response

        # If API is unavailable, use local analytics.
        return local_answer(
            question,
            context
        )

    except Exception as exc:

        print(f"Copilot error: {exc}")

        return (
            "Credora Finance encountered an analytics error.\n\n"
            "Please check the dataset, report files and "
            "application logs."
        )
