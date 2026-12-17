# Credora Finance Data Dictionary

## customers

| Column | Type | Description |
|---|---|---|
| customer_id | VARCHAR PK | Unique customer identifier |
| gender | VARCHAR | Male, Female, or Other |
| date_of_birth | DATE | Customer date of birth |
| age | INT | Age at the data snapshot |
| marital_status | VARCHAR | Marital status |
| dependents | INT | Number of dependents |
| education | VARCHAR | Highest education level |
| employment_type | VARCHAR | Employment category |
| annual_income | NUMERIC | Annual income in INR |
| city | VARCHAR | Customer city |
| state | VARCHAR | Customer state |
| residence_type | VARCHAR | Residential tenure category |
| years_at_residence | INT | Years at current residence |
| email / phone | VARCHAR | Contact fields; excluded from modelling and dashboards |
| kyc_status | VARCHAR | Verified, Pending, or Rejected |
| customer_since | DATE | Relationship start date |

## credit_history

| Column | Type | Description |
|---|---|---|
| credit_id | VARCHAR PK | Bureau record identifier |
| customer_id | VARCHAR FK | References customers.customer_id |
| as_of_date | DATE | Bureau snapshot date |
| credit_score | INT | Credit score from 300 to 900 |
| num_open_accounts | INT | Open credit accounts |
| num_credit_inquiries_6m | INT | Hard inquiries in the previous six months |
| credit_utilization_ratio | NUMERIC | Ratio from 0 to 1 |
| num_late_payments_30d / 90d | INT | Late-payment counts |
| num_defaults_prior | INT | Prior recorded defaults |
| bankruptcies | INT | Bankruptcy count |
| total_credit_limit | NUMERIC | Aggregate sanctioned credit |
| total_outstanding_debt | NUMERIC | Outstanding balance |
| oldest_account_age_months | INT | Age of oldest account |

## loan_applications

| Column | Type | Description |
|---|---|---|
| application_id | VARCHAR PK | Application identifier |
| customer_id | VARCHAR FK | References customers.customer_id |
| application_date | DATE | Application submission date |
| loan_type | VARCHAR | Personal, Home, Auto, Education, Business, or Gold |
| requested_amount | NUMERIC | Requested amount in INR |
| loan_term_months | INT | Requested term |
| interest_rate | NUMERIC | Annual interest rate |
| applicant_monthly_income | NUMERIC | Declared monthly income |
| existing_emi | NUMERIC | Existing monthly EMI |
| debt_to_income_ratio | NUMERIC | Debt-to-income indicator |
| collateral_flag | INT | 1 if collateral is offered |
| approval_status | VARCHAR | Approved, Rejected, or Under Review |
| approved_amount | NUMERIC | Approved amount |
| decision_date | DATE | Underwriting decision date |
| disbursed_flag | INT | 1 if disbursed |
| loan_default | INT nullable | 1 default, 0 repaid, NULL for non-disbursed applications |

## transactions

| Column | Type | Description |
|---|---|---|
| transaction_id | VARCHAR PK | Transaction identifier |
| customer_id | VARCHAR FK | References customers.customer_id |
| transaction_date | DATE | Transaction date |
| transaction_type | VARCHAR | Credit or Debit |
| category | VARCHAR | Transaction category |
| channel | VARCHAR | Transaction channel |
| amount | NUMERIC | Transaction amount |
| balance_after | NUMERIC | Account balance after transaction |

## Scored output

`data/scored/scored_customers.csv` contains `customer_id`, `application_id`,
`default_probability`, `risk_score`, and `risk_category`. Risk categories are
0-33 Low, 34-66 Medium, and 67-100 High.
