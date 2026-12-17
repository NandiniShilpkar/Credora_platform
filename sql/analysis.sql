-- Credora Finance analytical SQL layer

-- 1. Credit score distribution and risk indicators
SELECT
    CASE
        WHEN credit_score < 550 THEN 'Poor'
        WHEN credit_score < 650 THEN 'Fair'
        WHEN credit_score < 750 THEN 'Good'
        ELSE 'Excellent'
    END AS credit_band,
    COUNT(*) AS customers,
    ROUND(AVG(credit_utilization_ratio), 3) AS avg_utilization,
    ROUND(AVG(num_defaults_prior), 2) AS avg_prior_defaults
FROM credit_history
GROUP BY 1
ORDER BY MIN(credit_score);

-- 2. Monthly approval and rejection trends
SELECT
    DATE_TRUNC('month', application_date)::date AS month,
    COUNT(*) AS applications,
    COUNT(*) FILTER (WHERE approval_status = 'Approved') AS approved,
    COUNT(*) FILTER (WHERE approval_status = 'Rejected') AS rejected,
    ROUND(100.0 * COUNT(*) FILTER (WHERE approval_status = 'Approved') / NULLIF(COUNT(*), 0), 2) AS approval_rate
FROM loan_applications
GROUP BY 1
ORDER BY 1;

-- 3. Customer and credit segmentation
SELECT
    c.employment_type,
    c.residence_type,
    COUNT(*) AS customers,
    ROUND(AVG(ch.credit_score), 1) AS avg_credit_score,
    ROUND(AVG(c.annual_income), 2) AS avg_annual_income
FROM customers c
JOIN credit_history ch USING (customer_id)
GROUP BY 1, 2
ORDER BY customers DESC;

-- 4. High-risk customer identification
SELECT
    c.customer_id,
    c.city,
    c.state,
    ch.credit_score,
    ch.credit_utilization_ratio,
    ch.num_defaults_prior,
    ch.num_late_payments_90d
FROM customers c
JOIN credit_history ch USING (customer_id)
WHERE ch.credit_score < 600
   OR ch.credit_utilization_ratio >= 0.75
   OR ch.num_defaults_prior > 0
   OR ch.num_late_payments_90d > 0
ORDER BY ch.credit_score, ch.credit_utilization_ratio DESC;

-- 5. Default rate by loan type
SELECT
    loan_type,
    COUNT(*) FILTER (WHERE loan_default IS NOT NULL) AS disbursed,
    SUM(CASE WHEN loan_default = 1 THEN 1 ELSE 0 END) AS defaults,
    ROUND(100.0 * AVG(loan_default), 2) AS default_rate_pct
FROM loan_applications
WHERE disbursed_flag = 1
GROUP BY loan_type
ORDER BY default_rate_pct DESC;

-- 6. Loan amount distribution
SELECT
    loan_type,
    COUNT(*) AS applications,
    ROUND(MIN(requested_amount), 2) AS min_amount,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY requested_amount), 2) AS median_amount,
    ROUND(AVG(requested_amount), 2) AS avg_amount,
    ROUND(MAX(requested_amount), 2) AS max_amount
FROM loan_applications
GROUP BY loan_type
ORDER BY avg_amount DESC;

-- 7. Monthly approval statistics
SELECT
    DATE_TRUNC('month', application_date)::date AS application_month,
    COUNT(*) AS applications,
    ROUND(SUM(CASE WHEN approval_status = 'Approved' THEN 1 ELSE 0 END)::numeric
          / NULLIF(COUNT(*), 0) * 100, 2) AS approval_rate_pct,
    ROUND(AVG(requested_amount), 2) AS avg_requested_amount,
    ROUND(SUM(CASE WHEN approval_status = 'Approved' THEN approved_amount ELSE 0 END), 2) AS approved_value
FROM loan_applications
GROUP BY 1
ORDER BY 1;

-- 8. Risk categorisation using bureau and repayment indicators
SELECT
    customer_id,
    CASE
        WHEN credit_score >= 750 AND credit_utilization_ratio < 0.30
             AND num_late_payments_90d = 0 AND num_defaults_prior = 0 THEN 'Low'
        WHEN credit_score >= 600 AND credit_utilization_ratio < 0.75
             AND num_defaults_prior <= 1 THEN 'Medium'
        ELSE 'High'
    END AS risk_category,
    credit_score,
    credit_utilization_ratio,
    num_defaults_prior,
    num_late_payments_90d
FROM credit_history
ORDER BY
    CASE
        WHEN credit_score >= 750 AND credit_utilization_ratio < 0.30
             AND num_late_payments_90d = 0 AND num_defaults_prior = 0 THEN 1
        WHEN credit_score >= 600 AND credit_utilization_ratio < 0.75
             AND num_defaults_prior <= 1 THEN 2
        ELSE 3
    END,
    credit_score;

-- 9. Customer transaction behaviour
SELECT
    customer_id,
    COUNT(*) AS transaction_count,
    SUM(amount) FILTER (WHERE transaction_type = 'Credit') AS total_inflow,
    SUM(amount) FILTER (WHERE transaction_type = 'Debit') AS total_outflow,
    SUM(amount) FILTER (WHERE transaction_type = 'Credit') -
    SUM(amount) FILTER (WHERE transaction_type = 'Debit') AS net_cash_flow,
    SUM(amount) FILTER (WHERE category = 'EMI') AS emi_outflow,
    ROUND(AVG(balance_after), 2) AS avg_balance
FROM transactions
GROUP BY customer_id
ORDER BY total_outflow DESC NULLS LAST;

-- 10. Top predictors for loan default in the available cohort
SELECT
    loan_type,
    ROUND(AVG(credit_score), 1) AS avg_credit_score,
    ROUND(AVG(debt_to_income_ratio), 3) AS avg_dti,
    ROUND(AVG(credit_utilization_ratio), 3) AS avg_utilization,
    ROUND(100.0 * AVG(loan_default), 2) AS default_rate_pct
FROM loan_applications la
JOIN credit_history ch USING (customer_id)
WHERE la.loan_default IS NOT NULL
GROUP BY loan_type
ORDER BY default_rate_pct DESC;