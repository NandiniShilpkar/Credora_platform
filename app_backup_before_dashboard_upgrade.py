
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATA_FILE = ROOT / "data/processed/credora_model_dataset.csv"
METRICS_FILE = ROOT / "reports/final_evaluation/final_test_metrics.csv"
COMPARISON_FILE = ROOT / "reports/final_evaluation/final_candidate_comparison.csv"
AUDIT_FILE = ROOT / "reports/final_evaluation/final_test_audit_predictions.csv"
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

/* Information notice */
.notice {
    background: #172235;
    border-left: 4px solid #38BDF8;
    padding: 16px;
    border-radius: 9px;
    color: #DCE7F5;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
}

/* Select boxes */
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label {
    color: #E8EEF8 !important;
}

/* Divider */
hr {
    border-color: #34445B !important;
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
    "Model Performance": "▥",
    "Explainability": "◈",
    "Calibration": "◉"
}

if "active_page" not in st.session_state:
    st.session_state.active_page = "Executive Overview"


# BRANDING - ONLY ONE CREDORA
st.sidebar.markdown("""
<div style="
    display:flex;
    align-items:center;
    gap:14px;
    padding:18px 5px 22px 5px;
">
    <span style="font-size:34px;">💳</span>
    <div>
        <h2 style="
            color:#F3F7FF;
            font-size:26px;
            margin:0;
            font-weight:800;
        ">CREDORA</h2>
        <p style="
            color:#91A4BE;
            font-size:10px;
            letter-spacing:1px;
            margin:5px 0 0 0;
        ">FINANCE INTELLIGENCE PLATFORM</p>
    </div>
</div>
<hr>
<p class="sidebar-heading">MAIN MENU</p>
""", unsafe_allow_html=True)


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

    total = len(applications)

    customers = applications["customer_id"].nunique()

    defaults = int(
        applications["loan_default"].sum()
    )

    default_rate = (
        applications["loan_default"].mean() * 100
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Labelled Applications",
        f"{total:,}"
    )

    c2.metric(
        "Unique Customers",
        f"{customers:,}"
    )

    c3.metric(
        "Default Applications",
        f"{defaults:,}"
    )

    c4.metric(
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

    left, right = st.columns(2)

    with left:

        loan_types = (
            applications["loan_type"]
            .value_counts()
            .reset_index()
        )

        loan_types.columns = [
            "Loan Type",
            "Applications"
        ]

        fig = px.bar(
            loan_types,
            x="Loan Type",
            y="Applications",
            title="Applications by Loan Type"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        purpose = applications.groupby(
            "loan_purpose",
            as_index=False
        )["loan_default"].mean()

        purpose["default_rate"] = (
            purpose["loan_default"] * 100
        )

        fig = px.bar(
            purpose.sort_values(
                "default_rate",
                ascending=False
            ),
            x="loan_purpose",
            y="default_rate",
            title="Observed Default Rate by Loan Purpose"
        )

        fig.update_layout(
            xaxis_tickangle=-35
        )

        fig.update_yaxes(
            title="Default rate (%)"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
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
            bins=[-0.001, 0.30, 0.60, 1.001],
            labels=[
                "Lower score",
                "Intermediate score",
                "Higher score"
            ]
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
                "Lower score",
                "Intermediate score",
                "Higher score"
            ],
            default=[
                "Lower score",
                "Intermediate score",
                "Higher score"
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
# 7. FOOTER
# ==================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#94a3b8;
    padding:20px;
">

    <b>CREDORA FINANCE</b><br>

    Credit Risk & Loan Approval Analytics Platform<br>

    <small>
        Experimental analytics project |
        Not for automated lending decisions
    </small>

</div>
""", unsafe_allow_html=True)
