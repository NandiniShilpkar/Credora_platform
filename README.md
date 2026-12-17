# Credora Finance — Credit Risk & Loan Approval Analytics Platform

Credora Finance is an end-to-end, Streamlit-based credit-risk analytics platform
built from the supplied PRD. It includes a relational schema, analytical SQL,
reproducible feature/model pipeline, applicant scoring, risk bands, explainability,
calibration reports, an executive dashboard, and an AI finance copilot.

> **Responsible-use notice:** This project is for research and education. It must
> not be used as the sole basis for real loan approval, rejection, pricing, or
> other lending decisions. Fair-lending review and independent validation are
> required before real-world use.

## Features

- PostgreSQL/SQLAlchemy-compatible normalised data model
- Four-table schema with primary keys, foreign keys, indexes and checks
- Ten curated analytical SQL questions
- Reproducible train/test pipeline and 0-100 risk scoring
- Low, Medium, and High risk categories
- Executive, portfolio, applicant, explainability, calibration, and copilot views
- Historical model metrics and audit exports
- Interactive applicant-level default-risk estimate
- Downloadable prediction and filtered watchlist outputs

## Project structure

```text
data/
  raw/                    Source CSV files
  processed/              Modelling dataset
  scored/                 Scored customer output
docs/
  data_dictionary.md
  model_card.md
models/
  final/                  Fitted model pipelines
reports/
  final_evaluation/
  feature_importance/
  calibration/
sql/
  schema.sql
  analysis.sql
src/
  pipeline.py
  risk_score.py
  db/init_db.py
  features/feature_engineering.py
app.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add a PostgreSQL URL to `.env` only if you want database loading:

```text
DATABASE_URL=postgresql+psycopg://user:password@host/database
```

## Run the complete local pipeline

Place the four provided source CSVs in `data/raw/`:

- `customers.csv`
- `credit_history.csv`
- `loan_applications.csv`
- `transactions.csv`

Then run:

```bash
python src/pipeline.py
```

If the CSV files are absent, the pipeline intentionally generates deterministic
**synthetic demonstration data** with the expected entity counts. This fallback
is documented in `data/raw/README_SYNTHETIC.txt` and must not be treated as real
customer data.

## Load PostgreSQL

After creating `.env`, run:

```bash
python src/db/init_db.py
```

The loader creates the schema and imports the four CSV files.

## Run the dashboard

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open <https://share.streamlit.io/>.
3. Select **New app**.
4. Choose this repository and the `main` branch.
5. Set **Main file path** to `app.py`.
6. Deploy.

The Cloud deployment uses the committed deterministic synthetic demo data. No
database secret or API key is required for the dashboard. Optional OpenAI
Copilot access can be enabled with `OPENAI_API_KEY` in Streamlit Secrets.

If a real database is later connected, use Streamlit Secrets instead of
committing `.env` or credentials.

## Reproducibility

The pipeline uses a fixed seed of 42 and separates customer records across
training and test partitions. It writes the processed dataset, fitted pipelines,
metrics, audit predictions, and scored customer file.

## Required dashboard components

1. Loan approval rate
2. Observed default rate
3. Risk distribution
4. Credit score analysis
5. Geographic loan distribution
6. Monthly applications
7. Approval vs rejection trends
8. Filterable high-risk customer list

## Model and scoring

- Target: `loan_default`, for disbursed applications with observed outcomes
- Base threshold: 0.45
- Risk score: `round(default_probability * 100)`
- Low: 0-33
- Medium: 34-66
- High: 67-100

The project does not assign a final lending decision. The underwriter remains
responsible for reviewing evidence and making decisions.
