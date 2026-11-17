# Credora Finance
## Credit Risk & Loan Approval Analytics Platform

# Model Card

**Project:** Credora Finance  
**Model version:** 1.0 (experimental)  
**Primary model:** Logistic Regression  
**Decision threshold:** 0.45  
**Status:** Research and evaluation — not production-ready

---

## 1. Project Overview

Credora Finance is a credit risk analytics project designed to estimate the probability of loan default using applicant and loan application information.

The project includes:
- Data quality assessment and exploratory data analysis.
- Feature engineering and leakage assessment.
- Machine learning model development.
- Model comparison and threshold selection.
- Final test evaluation.
- Feature importance and SHAP analysis.
- Probability calibration experiments.

The intended purpose is analytical research and demonstration, not automated real-world loan approval.

## 2. Dataset Overview

The project database contains four main tables:

| Table | Rows |
|---|---:|
| Customers | 5,000 |
| Credit History | 5,000 |
| Loan Applications | 7,500 |
| Transactions | 40,079 |
| **Total** | **57,579** |

### Target variable

The target is `loan_default`.

| Target | Applications |
|---|---:|
| Non-default (0) | 2,606 |
| Default (1) | 797 |
| Unlabelled (NULL) | 4,097 |
| **Total** | **7,500** |

The labelled modelling cohort contains 3,403 applications.

Important: NULL target values were not converted to zero. The labelled cohort consists of historical disbursed applications. Therefore, the model's observed target population may not represent all loan applicants, including rejected applicants.

Dataset provenance and permission for use should be documented before any external or commercial deployment.

## 3. Data Preparation

Data preparation included:
- Initial data inspection.
- Duplicate and missing-value assessment.
- Relationship validation across tables.
- Feature engineering.
- Target distribution analysis.
- Leakage and feature-timing assessment.

The modelling dataset contains 3,403 labelled applications.

### Selected candidate features

- Age at application
- Applicant monthly income
- Existing EMI
- Loan type
- Loan purpose
- Requested loan amount
- Loan term in months

### Excluded or withheld variables

Some variables were excluded because their timing, definition, or availability at application submission was uncertain.

Examples:
- Interest rate and collateral flag: timing unclear.
- Annual income and employment type: customer snapshot timing unclear.
- Credit history: snapshot date was later than many application dates.
- Debt-to-income ratio: definition and calculation could not be verified.
- Transactions: only a subset of labelled applications had pre-application transactions.
- Approval status, decision date, approved amount and disbursement status: not available as application-time predictors.

Identifiers were retained for auditing and grouping, not used as predictive features.

## 4. Train, Validation and Test Strategy

A customer-grouped split was used to prevent the same customer appearing in multiple partitions.

| Partition | Applications | Customers | Default rate |
|---|---:|---:|---:|
| Training | 2,048 | 1,385 | 23.49% |
| Validation | 693 | 462 | 20.78% |
| Final test | 662 | 462 | 25.98% |

There was zero customer overlap between the three partitions.

The split was random and customer-grouped, not chronological. The date ranges overlap, so future-period generalisation has not been established.

Preprocessing was fitted on training data only.

## 5. Model Development

Two final candidate pipelines were evaluated:

### Logistic Regression
- Maximum iterations: 2,000
- Class weighting: balanced
- Random state: 42

### Random Forest
- Estimators: 400
- Maximum depth: 10
- Minimum samples split: 10
- Minimum samples leaf: 5
- Class weighting: balanced
- Random state: 42

Both pipelines used:
- Median imputation and standard scaling for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.

## 6. Validation Model Comparison

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | 0.7030 | 0.6821 |
| PR-AUC | 0.3638 | 0.3542 |

Logistic Regression performed better on both validation ranking metrics and was selected for the initial final evaluation.

## 7. Threshold Selection

The decision threshold was selected using validation data.

| Metric | Logistic Regression |
|---|---:|
| Threshold | 0.45 |
| Precision | 0.302 |
| Recall | 0.819 |
| F1-score | 0.4411 |
| Specificity | 0.503 |

The threshold favours detecting more defaults, at the cost of more false-positive predictions.

It was selected using F1-score, not a formal financial cost-benefit analysis.

## 8. Final Test Evaluation

The final test set was evaluated after model and threshold selection.

**Final test results:**

| Metric | Result |
|---|---:|
| Applications | 662 |
| Accuracy | 0.5438 |
| Precision | 0.3350 |
| Recall | 0.7674 |
| F1-score | 0.4664 |
| ROC-AUC | 0.6674 |
| PR-AUC | 0.3955 |
| Brier score | 0.2314 |

### Confusion matrix

| | Predicted non-default | Predicted default |
|---|---:|---:|
| Actual non-default | 228 | 262 |
| Actual default | 40 | 132 |

The model detected 132 of 172 actual defaults, but also classified 262 non-default applications as defaults.

These results indicate meaningful limitations. In particular, the false-positive count is high.

The final test results have already been examined. They must not be used repeatedly to tune the model while continuing to describe the same test set as independent.

## 9. Feature Importance and Explainability

Feature importance and SHAP analyses were performed for Logistic Regression and Random Forest.

Frequently influential features included:
- Applicant monthly income.
- Requested loan amount.
- Loan term.
- Existing EMI.
- Applicant age.

These are predictive associations in this dataset. They do not establish causal relationships.

SHAP values from different models should not be compared as if they were on an identical scale.

## 10. Calibration Experiment

A separate experiment used a customer-disjoint split of the validation data.

| Metric | Original | Platt calibrated |
|---|---:|---:|
| Brier score | 0.2101 | 0.1657 |
| Log loss | 0.6068 | 0.4997 |

The calibration-check subset contained 349 applications.

Observed default rate: 0.2378  
Expected Calibration Error: 0.0854

The experiment showed improved Brier score and log loss on this subset. However, calibration gaps remained, particularly in higher probability bins.

This is a limited experiment, not proof of reliable calibration across future populations. The calibration-check subset has already been examined and should not be treated as an untouched holdout.

## 11. Model Limitations and Risks

1. Only 3,403 applications have known target labels.
2. The labelled cohort consists of disbursed applications, creating possible selection bias.
3. The model has not been evaluated on rejected applications.
4. The split is not chronological.
5. External validation has not been performed.
6. False-positive predictions are substantial.
7. Calibration remains imperfect.
8. Fairness and subgroup performance have not been assessed.
9. Data provenance and commercial-use permissions require verification.
10. Data drift and model monitoring have not been implemented.
11. The threshold has not been optimised using actual lending costs.
12. No formal adverse-action explanation process has been established.

## 12. Responsible Use

This model must not be used as the sole basis for:
- Approving or rejecting real loan applications.
- Setting actual interest rates.
- Determining credit limits.
- Making legally consequential decisions about applicants.

Any future lending use would require appropriate legal and regulatory review, independent validation, fairness assessment, human oversight, explainability, security controls and monitoring.

## 13. Project Artifacts

Important project outputs include:

### Data
- `data/processed/credora_model_dataset.csv`
- `data/final_evaluation/train.csv`
- `data/final_evaluation/validation.csv`
- `data/final_evaluation/final_test.csv`

### Models
- `models/final/logistic_regression_pipeline.joblib`
- `models/final/random_forest_pipeline.joblib`
- `models/final/platt_calibrator.joblib`

### Reports
- `reports/final_evaluation/final_candidate_comparison.csv`
- `reports/final_evaluation/validation_threshold_comparison.csv`
- `reports/final_evaluation/final_test_metrics.csv`
- `reports/final_evaluation/calibration_metrics.csv`
- `reports/feature_importance/`
- `reports/calibration/`

## 14. Future Improvements

Recommended next steps:

1. Obtain more reliably labelled application data, including outcomes for rejected applications where appropriate.
2. Validate the model on a future-period holdout.
3. Investigate false-positive predictions.
4. Evaluate additional models and appropriate baselines.
5. Perform fairness and subgroup analysis.
6. Improve calibration on genuinely independent data.
7. Define business costs for false positives and false negatives.
8. Add model monitoring and drift detection.
9. Build an interactive Streamlit analytics dashboard.
10. Complete independent validation before considering any real-world use.

---

**Conclusion**

Credora Finance demonstrates an end-to-end credit risk machine learning workflow, including data preparation, leakage assessment, model comparison, explainability, threshold selection and calibration experiments.

The Logistic Regression pipeline is the current experimental candidate. Its results show potential for further investigation, but its false-positive rate, selection bias, validation limitations and unassessed fairness prevent real-world lending use at this stage.
