from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.copilot.engine import generate_answer

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
LOGISTIC_MODEL_FILE = (
    ROOT / "models/final/logistic_regression_pipeline.joblib"
)

CALIBRATOR_FILE = (
    ROOT / "models/final/platt_calibrator.joblib"
)
DATA_FILE = ROOT / "data/processed/credora_model_dataset.csv"
METRICS_FILE = ROOT / "reports/final_evaluation/final_test_metrics.csv"
COMPARISON_FILE = ROOT / "reports/final_evaluation/final_candidate_comparison.csv"
AUDIT_FILE = ROOT / "reports/final_evaluation/final_test_audit_predictions_public.csv"
THRESHOLD_FILE = ROOT / "reports/final_evaluation/validation_threshold_comparison.csv"

LOGISTIC_SHAP = ROOT / "reports/feature_importance/logistic_regression_shap_importance.csv"
RF_SHAP = ROOT / "reports/feature_importance/random_forest_shap_importance.csv"

CALIBRATION_FILE = ROOT / "reports/calibration/calibration_bin_report.csv"
CALIBRATION_METRICS = ROOT / "reports/final_evaluation/calibration_metrics.csv"

st.set_page_config(
    page_title="Credora Finance | Credit Risk Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. PROFESSIONAL DARK THEME
# ==================================================
st.markdown("""
<style>

/* ==============================
   SUGGESTED QUESTION BUTTONS
============================== */

/* Normal state */
div.stButton > button {
    background-color: #172033 !important;
    color: #E5E7EB !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}

/* Hover state */
div.stButton > button:hover {
    background-color: #1E3A5F !important;
    color: #FFFFFF !important;
    border-color: #38BDF8 !important;
}

/* Focus state */
div.stButton > button:focus,
div.stButton > button:focus-visible {
    background-color: #172033 !important;
    color: #FFFFFF !important;
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25) !important;
}

/* Button text */
div.stButton > button p {
    color: inherit !important;
}


/* ==============================
   FIX CHAT INPUT TEXT VISIBILITY
============================== */

div[data-testid="stChatInput"] {
    background-color: #F9FAFB !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 12px !important;
}

/* Actual typed text */
div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] textarea:focus,
div[data-testid="stChatInput"] input,
div[data-testid="stChatInput"] input:focus {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    background-color: transparent !important;
    caret-color: #2563EB !important;
    opacity: 1 !important;
}

/* Placeholder text */
div[data-testid="stChatInput"] textarea::placeholder {
    color: #6B7280 !important;
    -webkit-text-fill-color: #6B7280 !important;
    opacity: 1 !important;
}

/* Focus styling */
div[data-testid="stChatInput"]:focus-within {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.15) !important;
}

/* Send button */
div[data-testid="stChatInput"] button {
    background-color: #1F2937 !important;
    color: white !important;
}

div[data-testid="stChatInput"] button:hover {
    background-color: #2563EB !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #0B1220;
    color: #E8EEF8;
}

/* Top header */
header[data-testid="stHeader"] {
    background: #0B1220 !important;
    border-bottom: 1px solid #26364D !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stDecoration"] {
    display: none !important;
}

header[data-testid="stHeader"] button {
    color: #E8EEF8 !important;
}

/* Sidebar background */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101827 0%,
        #14243A 100%
    ) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* Brand section */
.credora-brand {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 18px 5px 25px 5px;
}

.credora-logo {
    font-size: 36px;
}

.credora-brand h2 {
    color: #F3F7FF;
    font-size: 25px;
    font-weight: 800;
    margin: 0;
}

.credora-brand p {
    color: #91A4BE;
    font-size: 10px;
    letter-spacing: 1.2px;
    margin-top: 5px;
}

/* Sidebar section headings */
.sidebar-heading {
    color: #91A4BE !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-top: 22px;
    margin-bottom: 12px;
}

/* Navigation buttons */
[data-testid="stSidebar"] div.stButton > button {
    min-height: 46px;
    border-radius: 10px;
    text-align: left;
    font-weight: 600;
    margin-bottom: 7px;
    transition: all 0.2s ease;
}

/* Inactive buttons */
[data-testid="stSidebar"] button[kind="secondary"] {
    background: transparent;
    color: #C2D0E2;
    border: 1px solid transparent;
}

/* Active button */
[data-testid="stSidebar"] button[kind="primary"] {
    background: #17649B;
    color: #FFFFFF;
    border: 1px solid #39BDF8;
    box-shadow: 0 4px 14px rgba(0, 130, 220, 0.18);
}

/* Hover */
[data-testid="stSidebar"] div.stButton > button:hover {
    border: 1px solid #36BDF5;
    color: #FFFFFF;
}

/* Model information panel */
.model-panel {
    background: #1B2B42;
    border: 1px solid #304763;
    border-radius: 12px;
    padding: 16px;
    color: #DCE7F5;
}

.model-panel p {
    color: #C4D2E3;
    font-size: 13px;
}

.experimental {
    display: inline-block;
    background: #59451F;
    color: #FFD77A !important;
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: bold;
}

/* Main headings */
h1, h2, h3 {
    color: #F5F7FC !important;
}

/* Text */
.stApp p,
.stApp label,
.stMarkdown {
    color: #E8EEF8;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #19263A;
    border: 1px solid #30415B;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #C2D0E2 !important;
}

[data-testid="stMetricValue"] {
    color: #F3F7FF !important;
}

/* Subtitle */
.subtitle {
    color: #A7B7CC;
    font-size: 16px;
}

/* ==================================================
   NOTICE BOXES & ALERTS
   ================================================== */

/* Custom notice */
.notice {
    background-color: #172235 !important;
    border-left: 4px solid #38BDF8 !important;
    padding: 16px;
    border-radius: 9px;
    color: #E8EEF8 !important;
}

.notice p,
.notice div,
.notice span,
.notice b,
.notice strong {
    color: #E8EEF8 !important;
}


/* Streamlit alerts */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    border: 1px solid #D6E3F0 !important;
}


/* Information alerts */
[data-testid="stAlert"]:has(svg[aria-label="Info"]) {
    background-color: #EAF4FF !important;
    border-left: 4px solid #38BDF8 !important;
}


/* Warning alerts */
[data-testid="stAlert"]:has(svg[aria-label="Warning"]) {
    background-color: #FFF8DB !important;
    border-left: 4px solid #F0B429 !important;
}


/* Success alerts */
[data-testid="stAlert"]:has(svg[aria-label="Success"]) {
    background-color: #E8F8EF !important;
    border-left: 4px solid #22C55E !important;
}


/* Error alerts */
[data-testid="stAlert"]:has(svg[aria-label="Error"]) {
    background-color: #FDECEC !important;
    border-left: 4px solid #EF4444 !important;
}


/* ALERT TEXT VISIBILITY - FINAL FIX */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlert"] strong {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    visibility: visible !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
}


/* Alert readability */
[data-testid="stAlert"] p {
    font-size: 14px !important;
    line-height: 1.7 !important;
}
/* KPI CARD TEXT VISIBILITY FIX */
[data-testid="stMetric"] {
    overflow: visible !important;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #F3F7FF !important;
    font-weight: 700 !important;
}

/* KPI labels */
[data-testid="stMetricLabel"] {
    color: #C7D2E5 !important;
}

/* KPI delta / percentage badges */
[data-testid="stMetricDelta"] {
    color: #0F5132 !important;
    background-color: #E8F5EE !important;
    border-radius: 20px !important;
    padding: 4px 10px !important;
}

/* Prevent clipping */
[data-testid="stHorizontalBlock"] {
    overflow: visible !important;
}

/* Better spacing */
[data-testid="stMetric"] {
    padding: 15px !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>

/* Force typed text to BLACK */
div[data-testid="stChatInput"] textarea {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #000000 !important;
    opacity: 1 !important;
}

/* Also target nested input elements */
div[data-testid="stChatInput"] textarea * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Placeholder */
div[data-testid="stChatInput"] textarea::placeholder {
    color: #666666 !important;
    -webkit-text-fill-color: #666666 !important;
    opacity: 1 !important;
}

/* Input container */
div[data-testid="stChatInput"] {
    background-color: #FFFFFF !important;
}

/* Focus */
div[data-testid="stChatInput"]:focus-within {
    border-color: #2563EB !important;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. DATA LOADING
# ==================================================

@st.cache_data
def load_csv(path):
    if not path.exists():
        return None

    return pd.read_csv(path)


applications = load_csv(DATA_FILE)
metrics = load_csv(METRICS_FILE)
comparison = load_csv(COMPARISON_FILE)
audit = load_csv(AUDIT_FILE)
thresholds = load_csv(THRESHOLD_FILE)

logistic_shap = load_csv(LOGISTIC_SHAP)
rf_shap = load_csv(RF_SHAP)

calibration = load_csv(CALIBRATION_FILE)
calibration_metrics = load_csv(CALIBRATION_METRICS)

# ==================================================
# 3B. RAW DATA LOADING FOR BUSINESS ANALYTICS
# ==================================================

RAW_DATA_DIR = ROOT / "data/raw"

ALL_APPLICATIONS_FILE = RAW_DATA_DIR / "loan_applications.csv"
CUSTOMERS_FILE = RAW_DATA_DIR / "customers.csv"
CREDIT_HISTORY_FILE = RAW_DATA_DIR / "credit_history.csv"

all_applications = load_csv(ALL_APPLICATIONS_FILE)
customers_raw = load_csv(CUSTOMERS_FILE)
credit_history_raw = load_csv(CREDIT_HISTORY_FILE)


# Validate raw datasets
raw_data_files = {
    "Loan Applications": all_applications,
    "Customers": customers_raw,
    "Credit History": credit_history_raw
}

missing_raw_datasets = [
    name for name, dataset in raw_data_files.items()
    if dataset is None
]

if missing_raw_datasets:
    st.warning(
        "Some raw datasets are missing: "
        + ", ".join(missing_raw_datasets)
    )


# Convert date columns
if all_applications is not None:
    all_applications["application_date"] = pd.to_datetime(
        all_applications["application_date"],
        errors="coerce"
    )

    all_applications["decision_date"] = pd.to_datetime(
        all_applications["decision_date"],
        errors="coerce"
    )


if customers_raw is not None:
    customers_raw["date_of_birth"] = pd.to_datetime(
        customers_raw["date_of_birth"],
        errors="coerce"
    )

    customers_raw["customer_since"] = pd.to_datetime(
        customers_raw["customer_since"],
        errors="coerce"
    )


if credit_history_raw is not None:
    credit_history_raw["as_of_date"] = pd.to_datetime(
        credit_history_raw["as_of_date"],
        errors="coerce"
    )
# ==================================================
# 4. DATA VALIDATION
# ==================================================

if applications is None:
    st.error(
        "Model dataset not found: "
        "data/processed/credora_model_dataset.csv"
    )
    st.stop()


required_columns = [
    "application_id",
    "customer_id",
    "application_date",
    "age_at_application",
    "applicant_monthly_income",
    "existing_emi",
    "loan_type",
    "loan_purpose",
    "requested_amount",
    "loan_term_months",
    "loan_default"
]

missing = [
    column for column in required_columns
    if column not in applications.columns
]

if missing:
    st.error(f"Missing dataset columns: {missing}")
    st.stop()


applications["application_date"] = pd.to_datetime(
    applications["application_date"],
    errors="coerce"
)

applications["loan_default"] = pd.to_numeric(
    applications["loan_default"],
    errors="coerce"
)

applications = applications.dropna(
    subset=["loan_default"]
).copy()

applications["loan_default"] = applications[
    "loan_default"
].astype(int)

if not applications["loan_default"].isin([0, 1]).all():
    st.error("Unexpected values found in loan_default.")
    st.stop()


if metrics is None or comparison is None or audit is None:
    st.error("One or more final evaluation reports are missing.")
    st.stop()

if metrics.empty or comparison.empty:
    st.error("Evaluation reports are empty.")
    st.stop()

metric = metrics.iloc[0]


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

pages = {
    "Executive Overview": "▦",
    "Loan Portfolio": "▣",
    "Applicant Risk Analysis": "♙",
    "Loan Risk Prediction": "◆",
    "Model Performance": "▥",
    "Explainability": "◈",
    "Calibration": "◉",
    "AI Finance Copilot": "✨",
}

if "active_page" not in st.session_state:
    st.session_state.active_page = "Executive Overview"


# ==================================================
# BRANDING - ONLY ONE CREDORA
# ==================================================

branding_html = """
<div style="display:flex; align-items:center; gap:14px; padding:18px 5px 22px 5px;">
    <span style="font-size:34px;">💳</span>
    <div>
        <h2 style="color:#F3F7FF; font-size:26px; margin:0; font-weight:800;">
            CREDORA
        </h2>
        <p style="color:#91A4BE; font-size:10px; letter-spacing:1px; margin:5px 0 0 0;">
            FINANCE INTELLIGENCE PLATFORM
        </p>
    </div>
</div>
<hr>
<p class="sidebar-heading">MAIN MENU</p>
"""

st.sidebar.markdown(branding_html, unsafe_allow_html=True)


# NAVIGATION BUTTONS
for label, symbol in pages.items():

    is_active = (
        st.session_state.active_page == label
    )

    if st.sidebar.button(
        f"{symbol}   {label}",
        key=f"nav_{label}",
        use_container_width=True,
        type="primary" if is_active else "secondary"
    ):
        st.session_state.active_page = label
        st.rerun()




# MODEL INFORMATION - NATIVE STREAMLIT COMPONENTS

st.sidebar.divider()

st.sidebar.subheader("MODEL INFORMATION")

with st.sidebar.container(border=True):

    st.markdown("**Primary Model**")
    st.write("Logistic Regression")

    st.markdown("**Decision Threshold**")
    st.write("0.45")

    st.markdown("**Model Status**")

    st.markdown("""
    <span style="
        display: inline-block;
        background-color: #3B3520;
        color: #FFD778;
        padding: 5px 12px;
        border: 1px solid #8A7135;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
    ">EXPERIMENTAL</span>
    """, unsafe_allow_html=True)


# CURRENT PAGE
page = st.session_state.active_page

# ==================================================
# 6. REUSABLE FUNCTIONS
# ==================================================

def style_chart(fig, height=380):

    fig.update_layout(
        height=height,
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        margin=dict(
            l=20,
            r=20,
            t=45,
            b=20
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cbd5e1")
        ),
        xaxis=dict(gridcolor="#263449"),
        yaxis=dict(gridcolor="#263449")
    )

    return fig


def money(value):
    return f"₹{value:,.0f}"


# ==================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ==================================================

if page == "Executive Overview":

    st.title("Executive Overview")

    st.markdown(
        '<p class="subtitle">'
        'Credit portfolio intelligence and risk monitoring'
        '</p>',
        unsafe_allow_html=True
    )

# ==============================================
# OVERALL APPLICATION METRICS (7,500 RAW RECORDS)
# ==============================================

    total_raw_applications = (
        len(all_applications)
        if all_applications is not None
        else 0
    )

    if all_applications is not None:

        status_counts = (
            all_applications["approval_status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .value_counts()
        )

        approved = int(
            status_counts.get("approved", 0)
        )

        rejected = int(
            status_counts.get("rejected", 0)
        )

        under_review = int(
            status_counts.get("under review", 0)
        )

        approval_rate = (
            approved / total_raw_applications * 100
            if total_raw_applications > 0
            else 0
        )

        rejection_rate = (
            rejected / total_raw_applications * 100
            if total_raw_applications > 0
            else 0
        )

    else:

        approved = 0
        rejected = 0
        under_review = 0
        approval_rate = 0
        rejection_rate = 0


# ==============================================
# LABELLED DEFAULT METRICS (3,403 RECORDS)
# ==============================================

    total = len(applications)

    customers = applications["customer_id"].nunique()

    defaults = int(
        applications["loan_default"].sum()
    )

    default_rate = (
        applications["loan_default"].mean() * 100
    )


    # ==============================================
    # EXECUTIVE KPI CARDS
    # ==============================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Applications",
            f"{total_raw_applications:,}"
        )

    # APPROVED APPLICATIONS
    with c2:
        st.metric(
            label="Approved Applications",
            value=f"{approved:,}"
        )

        st.markdown(
            f"""
            <div style="
                background:#E8F5EE;
                color:#176B45;
                padding:8px 14px;
                border-radius:30px;
                font-size:14px;
                font-weight:600;
                display:inline-block;
                white-space:nowrap;
                margin-top:5px;
            ">
                {approval_rate:.2f}% approval rate
            </div>
            """,
            unsafe_allow_html=True
        )

    # REJECTED APPLICATIONS
    with c3:
        st.metric(
            label="Rejected Applications",
            value=f"{rejected:,}"
        )

        st.markdown(
            f"""
            <div style="
                background:#FCE8E8;
                color:#A83232;
                padding:8px 14px;
                border-radius:30px;
                font-size:14px;
                font-weight:600;
                display:inline-block;
                white-space:nowrap;
                margin-top:5px;
            ">
                {rejection_rate:.2f}% rejection rate
            </div>
            """,
            unsafe_allow_html=True
        )

    # UNDER REVIEW
    with c4:
        st.metric(
            "Under Review",
            f"{under_review:,}"
        )

# ==============================================
# DEFAULT RISK KPI CARDS
# ==============================================

    d1, d2, d3, d4 = st.columns(4)

    d1.metric(
        "Labelled Applications",
        f"{total:,}"
    )

    d2.metric(
        "Unique Customers",
        f"{customers:,}"
    )

    d3.metric(
        "Default Applications",
        f"{defaults:,}"
    )

    d4.metric(
        "Observed Default Rate",
        f"{default_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Loan Default Distribution")

        distribution = (
            applications["loan_default"]
            .value_counts()
            .rename(
                index={
                    0: "Non-default",
                    1: "Default"
                }
            )
            .reset_index()
        )

        distribution.columns = [
            "Outcome",
            "Applications"
        ]

        fig = px.pie(
            distribution,
            names="Outcome",
            values="Applications",
            hole=0.62,
            title="Observed labelled outcomes"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.subheader("Applications Over Time")

        monthly = (
            applications
            .dropna(subset=["application_date"])
            .assign(
                month=lambda x:
                x["application_date"]
                .dt.to_period("M")
                .astype(str)
            )
            .groupby("month")
            .size()
            .reset_index(name="applications")
        )

        fig = px.line(
            monthly,
            x="month",
            y="applications",
            markers=True,
            title="Monthly labelled applications"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("Loan Portfolio Snapshot")

# ==============================================
# APPLICATION & DEFAULT ANALYTICS
# ==============================================

    left, right = st.columns(2)

# ----------------------------------------------
# APPLICATION STATUS DISTRIBUTION
# ----------------------------------------------

    with left:

        st.subheader("Application Status Distribution")

        if all_applications is not None:

            status_distribution = (
                all_applications["approval_status"]
                .astype(str)
                .str.strip()
                .str.title()
                .value_counts()
                .reset_index()
            )

            status_distribution.columns = [
                "Application Status",
                "Applications"
            ]

            fig = px.pie(
                status_distribution,
                names="Application Status",
                values="Applications",
                hole=0.62,
                title="All Loan Applications",
            )

            fig.update_traces(
                textposition="inside",
                textinfo="label+percent",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Applications: %{value:,}<br>"
                    "Percentage: %{percent}"
                    "<extra></extra>"
                )
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:

            st.warning(
                "Raw application dataset is unavailable."
            )


# ----------------------------------------------
# APPLICATIONS OVER TIME
# ----------------------------------------------

    with right:

        st.subheader("Applications Over Time")

        if all_applications is not None:

            monthly = (
                all_applications
                .dropna(subset=["application_date"])
                .assign(
                    month=lambda x:
                    x["application_date"]
                    .dt.to_period("M")
                    .astype(str)
                )
                .groupby("month")
                .size()
                .reset_index(name="applications")
            )

            fig = px.line(
                monthly,
                x="month",
                y="applications",
                markers=True,
                title="Monthly Applications (All Records)"
            )

            fig.update_traces(
                line=dict(width=3),
                marker=dict(size=7)
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:

            st.warning(
                "Raw application dataset is unavailable."
            )
# ==================================================
# GEOGRAPHIC ANALYTICS
# ==================================================

    st.divider()

    st.subheader("🗺️ Geographic Analytics")

    st.caption(
        "State-level analysis of loan applications, approvals, "
        "rejections, and observed defaults."
    )

    if all_applications is not None and customers_raw is not None:

        # ----------------------------------------------
        # JOIN APPLICATIONS WITH CUSTOMER LOCATION
        # ----------------------------------------------

        geographic_data = all_applications.merge(
            customers_raw[["customer_id", "state"]],
            on="customer_id",
            how="left"
        )

        geographic_data = geographic_data.dropna(
            subset=["state"]
        )

        # ----------------------------------------------
        # STATE-WISE APPLICATION METRICS
        # ----------------------------------------------

        state_metrics = (
            geographic_data
            .groupby("state")
            .agg(
                total_applications=("application_id", "count"),
                approved_applications=(
                    "approval_status",
                    lambda x: (x == "Approved").sum()
                ),
                rejected_applications=(
                    "approval_status",
                    lambda x: (x == "Rejected").sum()
                ),
                under_review_applications=(
                    "approval_status",
                    lambda x: (x == "Under Review").sum()
                )
            )
            .reset_index()
        )

        state_metrics["approval_rate"] = (
            state_metrics["approved_applications"]
            / state_metrics["total_applications"]
            * 100
        )

        state_metrics["rejection_rate"] = (
            state_metrics["rejected_applications"]
            / state_metrics["total_applications"]
            * 100
        )

        # ----------------------------------------------
        # DEFAULT METRICS - LABELLED DATA ONLY
        # ----------------------------------------------

        labelled_geographic_data = applications.merge(
            customers_raw[["customer_id", "state"]],
            on="customer_id",
            how="left"
        )

        default_metrics = (
            labelled_geographic_data
            .groupby("state")
            .agg(
                labelled_applications=("loan_default", "count"),
                defaults=("loan_default", "sum")
            )
            .reset_index()
        )

        default_metrics["default_rate"] = (
            default_metrics["defaults"]
            / default_metrics["labelled_applications"]
            * 100
        )

        # ----------------------------------------------
        # COMBINE GEOGRAPHIC DATA
        # ----------------------------------------------

        state_metrics = state_metrics.merge(
            default_metrics,
            on="state",
            how="left"
        )

        state_metrics["default_rate"] = (
            state_metrics["default_rate"].fillna(0)
        )

        state_metrics = state_metrics.sort_values(
            "total_applications",
            ascending=False
        )

        # ----------------------------------------------
        # GEOGRAPHIC KPI CARDS
        # ----------------------------------------------

        top_state = state_metrics.iloc[0]["state"]

        total_states = state_metrics["state"].nunique()

        total_geo_applications = (
            state_metrics["total_applications"].sum()
        )

        avg_approval_rate = (
            state_metrics["approved_applications"].sum()
            / total_geo_applications
            * 100
        )

        geo_kpi1, geo_kpi2, geo_kpi3, geo_kpi4 = st.columns(4)

        with geo_kpi1:

            st.metric(
                "States Covered",
                total_states
            )

        with geo_kpi2:

            st.metric(
                "Top State",
                top_state
            )

        with geo_kpi3:

            st.metric(
                "Applications",
                f"{total_geo_applications:,}"
            )

        with geo_kpi4:

            st.metric(
                "Overall Approval Rate",
                f"{avg_approval_rate:.2f}%"
            )

        # ----------------------------------------------
        # STATE-WISE APPLICATION DISTRIBUTION
        # ----------------------------------------------

        geo_left, geo_right = st.columns(2)

        with geo_left:

            st.subheader("Applications by State")

            fig = px.bar(
                state_metrics.head(10),
                x="state",
                y="total_applications",
                text="total_applications",
                title="Top 10 States by Application Volume"
            )

            fig.update_traces(
                textposition="outside"
            )

            fig.update_layout(
                xaxis_title="State",
                yaxis_title="Applications"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # ----------------------------------------------
        # APPROVAL RATE BY STATE
        # ----------------------------------------------

        with geo_right:

            st.subheader("Approval Rate by State")

            approval_chart_data = state_metrics.sort_values(
                "approval_rate",
                ascending=False
            )

            fig = px.bar(
                approval_chart_data,
                x="state",
                y="approval_rate",
                title="State-wise Approval Rate (%)",
                text="approval_rate"
            )

            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside"
            )

            fig.update_layout(
                xaxis_title="State",
                yaxis_title="Approval Rate (%)"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # ----------------------------------------------
        # DEFAULT RATE BY STATE
        # ----------------------------------------------

        st.subheader("Observed Default Rate by State")

        default_chart_data = state_metrics.sort_values(
            "default_rate",
            ascending=False
        )

        fig = px.bar(
            default_chart_data,
            x="state",
            y="default_rate",
            color="default_rate",
            title="State-wise Default Rate (%)",
            text="default_rate"
        )

        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )

        fig.update_layout(
            xaxis_title="State",
            yaxis_title="Observed Default Rate (%)"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        # ----------------------------------------------
        # STATE-WISE DATA TABLE
        # ----------------------------------------------

        st.subheader("State-wise Analytics Table")

        display_geo = state_metrics[
            [
                "state",
                "total_applications",
                "approved_applications",
                "rejected_applications",
                "under_review_applications",
                "approval_rate",
                "rejection_rate",
                "labelled_applications",
                "defaults",
                "default_rate"
            ]
        ].copy()

        display_geo.columns = [
            "State",
            "Total Applications",
            "Approved",
            "Rejected",
            "Under Review",
            "Approval Rate (%)",
            "Rejection Rate (%)",
            "Labelled Applications",
            "Defaults",
            "Default Rate (%)"
        ]

        display_geo = display_geo.round(2)

        st.dataframe(
            display_geo,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Geographic analytics unavailable. "
            "Customer and application datasets are required."
        )
    st.markdown("""
        <div class="notice">
            <b>Data scope:</b> Portfolio statistics describe
            the 3,403 labelled historical applications.
            They do not represent all 7,500 applications
            in the raw loan application table.
        </div>
    """, unsafe_allow_html=True)


# ==================================================
# PAGE 2: LOAN PORTFOLIO
# ==================================================

elif page == "Loan Portfolio":

    st.title("Loan Portfolio Analytics")

    st.caption(
        "Explore the composition and observed outcomes "
        "of labelled applications."
    )

    left, right = st.columns(2)

    with left:

        loan_type = st.selectbox(
            "Select Loan Type",
            ["All"] + sorted(
                applications["loan_type"]
                .dropna()
                .unique()
                .tolist()
            )
        )

    with right:

        purpose = st.selectbox(
            "Select Loan Purpose",
            ["All"] + sorted(
                applications["loan_purpose"]
                .dropna()
                .unique()
                .tolist()
            )
        )

    filtered = applications.copy()

    if loan_type != "All":
        filtered = filtered[
            filtered["loan_type"] == loan_type
        ]

    if purpose != "All":
        filtered = filtered[
            filtered["loan_purpose"] == purpose
        ]

    if filtered.empty:

        st.info(
            "No applications match the selected filters."
        )

    else:

        a, b, c = st.columns(3)

        a.metric(
            "Applications",
            f"{len(filtered):,}"
        )

        b.metric(
            "Average Requested Amount",
            money(filtered["requested_amount"].mean())
        )

        c.metric(
            "Default Rate",
            f"{filtered['loan_default'].mean() * 100:.2f}%"
        )

        st.subheader(
            "Requested Loan Amount Distribution"
        )

        fig = px.histogram(
            filtered,
            x="requested_amount",
            color="loan_default",
            nbins=35,
            barmode="overlay",
            opacity=0.75,
            labels={
                "loan_default": "Default (0 = No, 1 = Yes)"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.subheader("Loan Term Analysis")

        term = filtered.groupby(
            "loan_term_months",
            as_index=False
        )["loan_default"].mean()

        term["default_rate"] = (
            term["loan_default"] * 100
        )

        fig = px.bar(
            term,
            x="loan_term_months",
            y="default_rate",
            labels={
                "loan_term_months": "Loan term (months)",
                "default_rate": "Observed default rate (%)"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.subheader("Filtered Applications")

        st.dataframe(
            filtered[
                [
                    "application_id",
                    "application_date",
                    "loan_type",
                    "loan_purpose",
                    "requested_amount",
                    "loan_term_months",
                    "loan_default"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# PAGE 3: APPLICANT RISK ANALYSIS
# ==================================================

elif page == "Applicant Risk Analysis":

    st.title("Applicant Risk Analysis")

    st.caption(
        "Explore recorded final-test predictions. "
        "These are historical research outputs."
    )

    if audit is None or audit.empty:

        st.error(
            "Final test audit predictions are unavailable."
        )

    else:

        risk_data = audit.copy()

        risk_data["risk_band"] = pd.cut(
            risk_data["default_probability"],
            bins=[-0.001, 0.33, 0.66, 1.001],
            labels=["Low", "Medium", "High"]
        )

        a, b, c = st.columns(3)

        a.metric(
            "Test Applications",
            f"{len(risk_data):,}"
        )

        b.metric(
            "Mean Predicted Probability",
            f"{risk_data['default_probability'].mean() * 100:.2f}%"
        )

        c.metric(
            "Threshold",
            f"{risk_data['threshold'].iloc[0]:.2f}"
        )

        fig = px.histogram(
            risk_data,
            x="default_probability",
            nbins=30,
            color="risk_band",
            title="Final Test Predicted Probability Distribution"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.subheader("Risk Score Filters")

        selected_band = st.multiselect(
            "Select score bands",
            [
                "Low",
                "Medium",
                "High"
            ],
            default=[
                "Low",
                "Medium",
                "High"
            ]
        )

        filtered = risk_data[
            risk_data["risk_band"]
            .astype(str)
            .isin(selected_band)
        ]

        st.dataframe(
            filtered[
                [
                    "application_id",
                    "application_date",
                    "default_probability",
                    "predicted_default",
                    "loan_default",
                    "risk_band"
                ]
            ].sort_values(
                "default_probability",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download filtered historical predictions",
            filtered.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="credora_historical_risk_predictions.csv",
            mime="text/csv"
        )

        st.info(
            "Risk bands are descriptive groupings of historical "
            "model scores, not approved lending categories "
            "or individual credit decisions."
        )


# ==================================================
# PAGE 4: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Validation comparison and final test evaluation"
    )

    st.subheader("Validation Candidate Comparison")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="ROC-AUC",
            x=comparison["model"],
            y=comparison["roc_auc"]
        )
    )

    fig.add_trace(
        go.Bar(
            name="PR-AUC",
            x=comparison["model"],
            y=comparison["pr_auc"]
        )
    )

    fig.update_layout(
        barmode="group",
        title="Validation Model Comparison",
        yaxis_title="Score",
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.divider()

    st.subheader(
        "Final Test Results — Logistic Regression"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "ROC-AUC",
        f"{metric['roc_auc']:.3f}"
    )

    b.metric(
        "PR-AUC",
        f"{metric['pr_auc']:.3f}"
    )

    c.metric(
        "Precision",
        f"{metric['precision']:.3f}"
    )

    d.metric(
        "Recall",
        f"{metric['recall']:.3f}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Accuracy",
        f"{metric['accuracy']:.3f}"
    )

    b.metric(
        "F1 Score",
        f"{metric['f1_score']:.3f}"
    )

    c.metric(
        "Brier Score",
        f"{metric['brier_score']:.3f}"
    )

    d.metric(
        "Threshold",
        f"{metric['threshold']:.2f}"
    )

    st.subheader("Confusion Matrix")

    matrix = [
        [
            int(metric["true_negatives"]),
            int(metric["false_positives"])
        ],
        [
            int(metric["false_negatives"]),
            int(metric["true_positives"])
        ]
    ]

    fig = px.imshow(
        matrix,
        text_auto=True,
        x=[
            "Predicted non-default",
            "Predicted default"
        ],
        y=[
            "Actual non-default",
            "Actual default"
        ],
        color_continuous_scale="Blues",
        title="Final Test Confusion Matrix"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.warning(
        f"False positives: {int(metric['false_positives'])}. "
        f"False negatives: {int(metric['false_negatives'])}. "
        "The model is experimental and is not ready "
        "for real lending decisions."
    )

    st.subheader("Validation Threshold Analysis")

    if thresholds is not None:

        selected_model = st.selectbox(
            "Select model",
            thresholds["model"].unique().tolist()
        )

        selected_thresholds = thresholds[
            thresholds["model"] == selected_model
        ]

        fig = go.Figure()

        for col in [
            "precision",
            "recall",
            "f1_score",
            "specificity"
        ]:

            if col in selected_thresholds.columns:

                fig.add_trace(
                    go.Scatter(
                        x=selected_thresholds["threshold"],
                        y=selected_thresholds[col],
                        mode="lines+markers",
                        name=col.replace(
                            "_",
                            " "
                        ).title()
                    )
                )

        fig.update_layout(
            title="Validation Metrics Across Thresholds",
            xaxis_title="Decision threshold",
            yaxis_title="Metric",
            yaxis_range=[0, 1]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )


# ==================================================
# PAGE 5: EXPLAINABILITY
# ==================================================

elif page == "Explainability":

    st.title("Model Explainability")

    st.caption(
        "Understand which encoded features influenced "
        "model predictions."
    )

    # This radio control is on the main page,
    # not in the sidebar navigation.

    model_choice = st.radio(
        "Choose model",
        [
            "Logistic Regression",
            "Random Forest"
        ],
        horizontal=True
    )

    shap_data = (
        logistic_shap
        if model_choice == "Logistic Regression"
        else rf_shap
    )

    if shap_data is not None:

        shap_col = "mean_absolute_shap"

        if shap_col in shap_data.columns:

            fig = px.bar(
                shap_data.sort_values(
                    shap_col,
                    ascending=True
                ).tail(15),
                x=shap_col,
                y="feature",
                orientation="h",
                title=f"{model_choice}: Mean Absolute SHAP"
            )

            st.plotly_chart(
                style_chart(fig, 520),
                use_container_width=True
            )

            st.dataframe(
                shap_data.sort_values(
                    shap_col,
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

    else:

        st.warning(
            "SHAP report not found for the selected model."
        )

    st.info(
        "SHAP importance describes predictive contribution "
        "in this dataset. It does not establish causality or fairness."
    )


# ==================================================
# PAGE 6: CALIBRATION
# ==================================================

elif page == "Calibration":

    st.title("Probability Calibration")

    st.caption(
        "Examine whether predicted probabilities "
        "correspond to observed outcomes."
    )

    if (
        calibration_metrics is not None
        and not calibration_metrics.empty
    ):

        cm = calibration_metrics.iloc[0]

        a, b = st.columns(2)

        a.metric(
            "Original Brier Score",
            f"{cm['original_brier_score']:.4f}"
        )

        b.metric(
            "Calibrated Brier Score",
            f"{cm['calibrated_brier_score']:.4f}"
        )

        a, b = st.columns(2)

        a.metric(
            "Original Log Loss",
            f"{cm['original_log_loss']:.4f}"
        )

        b.metric(
            "Calibrated Log Loss",
            f"{cm['calibrated_log_loss']:.4f}"
        )

    if calibration is not None:

        st.subheader("Calibration Bin Analysis")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=calibration[
                    "average_calibrated_probability"
                ],
                y=calibration[
                    "observed_default_rate"
                ],
                mode="lines+markers",
                name="Calibrated model"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect calibration",
                line=dict(dash="dash")
            )
        )

        fig.update_layout(
            title=(
                "Observed Default Rate vs "
                "Calibrated Probability"
            ),
            xaxis_title="Average calibrated probability",
            yaxis_title="Observed default rate",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.dataframe(
            calibration,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Calibration bin report not found."
        )

    st.warning(
        "Calibration was evaluated on a limited validation subset. "
        "The improvement is experimental and requires further "
        "independent validation."
    )

# ==================================================
# PAGE 7: LOAN RISK PREDICTION
# ==================================================

elif page == "Loan Risk Prediction":

    st.title("Loan Risk Prediction")

    st.caption(
        "Experimental applicant-level default risk estimation "
        "using the trained Logistic Regression model."
    )

    st.warning(
        "This tool is for research and educational purposes only. "
        "Predictions must not be used as the sole basis for "
        "loan approval, rejection, pricing, or other lending decisions."
    )

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    @st.cache_resource
    def load_prediction_model():

        model_path = (
            ROOT / "models/final/"
            "logistic_regression_pipeline.joblib"
        )

        return joblib.load(model_path)

    try:

        prediction_model = load_prediction_model()

    except Exception as e:

        st.error(
            f"Unable to load prediction model: {e}"
        )

        st.stop()

    # --------------------------------------------------
    # INPUT FORM
    # --------------------------------------------------

    st.subheader("Applicant Information")

    with st.form("loan_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Applicant Age",
                min_value=17,
                max_value=100,
                value=30,
                step=1
            )

            monthly_income = st.number_input(
                "Monthly Income (₹)",
                min_value=1,
                max_value=10000000,
                value=50000,
                step=1000
            )

            existing_emi = st.number_input(
                "Existing Monthly EMI (₹)",
                min_value=0,
                max_value=10000000,
                value=5000,
                step=500
            )

            loan_type = st.selectbox(
                "Loan Type",
                [
                    "Personal",
                    "Auto",
                    "Gold",
                    "Education",
                    "Home",
                    "Business"
                ]
            )

        with col2:

            requested_amount = st.number_input(
                "Requested Loan Amount (₹)",
                min_value=33000,
                max_value=50000000,
                value=500000,
                step=10000
            )

            loan_term_months = st.number_input(
                "Loan Tenure (Months)",
                min_value=12,
                max_value=240,
                value=36,
                step=12
            )

            loan_purpose = st.selectbox(
                "Loan Purpose",
                [
                    "Gold Loan",
                    "Travel",
                    "Medical Emergency",
                    "Home Renovation",
                    "Wedding",
                    "Debt Consolidation",
                    "New Car",
                    "Two Wheeler",
                    "Used Car",
                    "Skill Certification",
                    "Higher Studies India",
                    "Business Expansion",
                    "Study Abroad",
                    "Working Capital",
                    "Equipment Purchase",
                    "Home Construction",
                    "Plot Purchase",
                    "Balance Transfer",
                    "Home Purchase"
                ]
            )

        submitted = st.form_submit_button(
            "🔍 Analyze Applicant Risk",
            use_container_width=True
        )

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if submitted:

        applicant_data = pd.DataFrame(
            [
                {
                    "age_at_application": age,
                    "applicant_monthly_income": monthly_income,
                    "existing_emi": existing_emi,
                    "requested_amount": requested_amount,
                    "loan_term_months": loan_term_months,
                    "loan_type": loan_type,
                    "loan_purpose": loan_purpose
                }
            ]
        )

        try:

            probability = prediction_model.predict_proba(
                applicant_data
            )[0][1]

            probability_percentage = probability * 100

            # --------------------------------------------------
            # DESCRIPTIVE RISK BANDS
            # --------------------------------------------------

            risk_score = int(round(probability * 100))

            if risk_score <= 33:

                risk_label = "Low"
                risk_color = "🟢"

            elif risk_score <= 66:

                risk_label = "Medium"
                risk_color = "🟡"

            else:

                risk_label = "High"
                risk_color = "🔴"

            # --------------------------------------------------
            # FINANCIAL INDICATORS
            # --------------------------------------------------

            emi_to_income_ratio = (
                existing_emi / monthly_income
            ) * 100

            loan_to_annual_income_ratio = (
                requested_amount /
                (monthly_income * 12)
            )

            # --------------------------------------------------
            # RESULTS
            # --------------------------------------------------

            st.divider()

            st.subheader("Prediction Results")

            metric1, metric2, metric3 = st.columns(3)

            with metric1:

                st.metric(
                    "Estimated Default Probability",
                    f"{probability_percentage:.2f}%"
                )

            with metric2:

                st.metric(
                    "Risk Category",
                    risk_label
                )

            with metric3:

                st.metric(
                    "Model",
                    "Logistic Regression"
                )

            st.markdown(
                f"### {risk_color} {risk_label}"
            )

            st.progress(
                float(probability)
            )

            st.caption(
                "The probability represents the model's estimated "
                "likelihood of default based on patterns learned "
                "from the historical dataset."
            )

            # --------------------------------------------------
            # APPLICANT FINANCIAL INDICATORS
            # --------------------------------------------------

            st.subheader("Applicant Financial Indicators")

            indicator1, indicator2, indicator3 = st.columns(3)

            with indicator1:

                st.metric(
                    "Existing EMI / Income",
                    f"{emi_to_income_ratio:.2f}%"
                )

            with indicator2:

                st.metric(
                    "Loan / Annual Income",
                    f"{loan_to_annual_income_ratio:.2f}x"
                )

            with indicator3:

                st.metric(
                    "Requested Loan",
                    f"₹{requested_amount:,.0f}"
                )

            # --------------------------------------------------
            # APPLICANT SUMMARY
            # --------------------------------------------------

            st.subheader("Applicant Summary")

            summary_data = {
                "Applicant Age": age,
                "Monthly Income": f"₹{monthly_income:,.0f}",
                "Existing EMI": f"₹{existing_emi:,.0f}",
                "Loan Type": loan_type,
                "Loan Purpose": loan_purpose,
                "Requested Amount": f"₹{requested_amount:,.0f}",
                "Loan Tenure": f"{loan_term_months} months",
                "Estimated Default Probability": (
                    f"{probability_percentage:.2f}%"
                ),
                "Descriptive Risk Category": risk_label
            }

            summary_df = pd.DataFrame(
                list(summary_data.items()),
                columns=["Metric", "Value"]
            )

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # DOWNLOAD REPORT
            # --------------------------------------------------

            report_data = applicant_data.copy()

            report_data["predicted_default_probability"] = (
                probability
            )

            report_data["predicted_default_probability_pct"] = (
                probability_percentage
            )

            report_data["descriptive_risk_category"] = (
                risk_label
            )

            report_data["existing_emi_to_income_pct"] = (
                emi_to_income_ratio
            )

            report_data["loan_to_annual_income_ratio"] = (
                loan_to_annual_income_ratio
            )

            st.download_button(
                label="⬇️ Download Prediction Report",
                data=report_data.to_csv(
                    index=False
                ),
                file_name="credora_loan_risk_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

            # --------------------------------------------------
            # DISCLAIMER
            # --------------------------------------------------

            st.info(
                "Risk categories are descriptive bands created "
                "for this experimental dashboard. They are not "
                "validated lending thresholds. The model was trained "
                "on historical data and may have limitations, "
                "including selection bias, imperfect calibration, "
                "and limited generalizability."
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )

            st.exception(e)



# ============================================================
# AI FINANCE COPILOT
# ============================================================

elif page == "AI Finance Copilot":

    st.title("✨ AI Finance Copilot")

    st.markdown(
        """
        Ask questions about Credora Finance's loan portfolio,
        risk analysis, model performance, explainability,
        calibration, and financial analytics.
        """
    )

    st.caption(
        "Research and analytics assistant | "
        "Answers are based on available project data."
    )

    # Suggested questions
    st.markdown("### 💡 Suggested Questions")

    suggested_questions = [
        "What is the overall default rate?",
        "Summarize the loan portfolio.",
        "Which loan types have the highest default risk?",
        "How is the Logistic Regression model performing?",
        "Explain the model's limitations.",
        "What are the most important risk factors?",
    ]

    cols = st.columns(3)

    for i, question in enumerate(suggested_questions):

        with cols[i % 3]:

            if st.button(
                question,
                key=f"copilot_question_{i}",
                use_container_width=True
            ):

                st.session_state.copilot_question = question

    # Initialize chat history
    if "copilot_history" not in st.session_state:

        st.session_state.copilot_history = []

    # Display conversation
    st.markdown("---")
    st.markdown("### 💬 Conversation")

    for message in st.session_state.copilot_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Chat input
    user_question = st.chat_input(
        "Ask Credora Finance anything about your analytics..."
    )

    # Handle suggested question
    if "copilot_question" in st.session_state:

        user_question = st.session_state.copilot_question

        del st.session_state.copilot_question

    # Process question
    if user_question:

        # Display user question
        st.session_state.copilot_history.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):

            st.markdown(user_question)

        # Generate response
        with st.chat_message("assistant"):

            with st.spinner("Analyzing Credora Finance data..."):

                try:

                    response = generate_answer(user_question)

                    st.markdown(response)

                except Exception as e:

                    response = (
                        f"An error occurred while generating the answer: {e}"
                    )

                    st.error(response)

        # Save assistant response
        st.session_state.copilot_history.append(
            {
                "role": "assistant",
                "content": response
            }
        )

    # Clear conversation
    st.markdown("---")

    if st.button("🗑️ Clear Conversation"):

        st.session_state.copilot_history = []

        st.rerun()


# ==================================================
# 7. FOOTER
# ==================================================

st.divider()

with st.container(border=True):

    footer_left, footer_right = st.columns(
        [3, 1]
    )

    with footer_left:

        st.markdown(
            "### 💳 CREDORA FINANCE"
        )

        st.caption(
            "Credit Risk & Loan Approval Analytics Platform"
        )

    with footer_right:

        st.markdown(
            "**🟡 EXPERIMENTAL PROJECT**"
        )

        st.caption(
            "Built for Credit Risk Analytics"
        )

    st.divider()

    footer_bottom_left, footer_bottom_right = st.columns(2)

    with footer_bottom_left:

        st.caption(
            "© 2026 Credora Finance Analytics"
        )

    with footer_bottom_right:

        st.caption(
            "Not for automated lending decisions"
        )