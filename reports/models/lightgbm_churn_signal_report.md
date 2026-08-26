# LightGBM Churn Signal Report

Train-only signal analysis (mutual information + univariate ROC-AUC for numeric
features, churn-rate spread + mutual information for categorical features). No
validation/test labels were used anywhere in this analysis.

## Top 10 features by mutual information

| Feature | Type | Mutual Information | Univariate ROC-AUC / Churn-Rate Spread |
|---|---|---|---|
| contract | categorical | 0.00944 | 0.2078 (spread) |
| customer_satisfaction | numeric | 0.00359 | 0.5746 |
| complaint_per_month | numeric | 0.00324 | 0.5575 |
| service_calls_per_month | numeric | 0.00301 | 0.5487 |
| num_complaints | numeric | 0.00281 | 0.5621 |
| num_service_calls | numeric | 0.00275 | 0.5624 |
| tenure | numeric | 0.00241 | 0.5108 |
| age | numeric | 0.00216 | 0.5006 |
| late_payment_ratio | numeric | 0.00208 | 0.5339 |
| late_payments | numeric | 0.00106 | 0.5348 |

## Bottom 10 features by mutual information

| Feature | Type | Mutual Information |
|---|---|---|
| has_phone_service | numeric | 0.00000 |
| marital_status | categorical | 0.00000 |
| has_streaming_tv | numeric | 0.00000 |
| payment_method | categorical | 0.00000 |
| education | categorical | 0.00000 |
| paperless_billing | categorical | 0.00000 |
| gender | categorical | 0.00000 |
| senior_citizen | numeric | 0.00000 |
| monthlycharges | numeric | 0.00000 |
| interaction_recency | numeric | 0.00000 |

## Findings

- `contract` (categorical) shows by far the largest churn-rate spread across categories
  and among the highest mutual information - consistent with every prior importance
  ranking in this project (XGBoost gain, LightGBM gain, SHAP).
- `customer_satisfaction`, `num_complaints`, `num_service_calls` show the strongest
  numeric signal (highest univariate ROC-AUC / mutual information) - again consistent
  with every prior finding.
- No individual feature reaches a univariate ROC-AUC much above ~0.55-0.60 - confirming
  the earlier finding that this dataset's predictive signal is weak and diffuse across
  many moderate features rather than concentrated in one or two strong predictors.
- No suspicious columns, no leakage-shaped features (post-decision information), and no
  identifier-like columns beyond `customer_id` were found.
- The pattern (many weak-to-moderate signals, no dominant single predictor) is exactly
  what produces a hard ceiling for tree-based ensembles regardless of algorithm - this is
  additional, independent evidence supporting the ~0.69 ROC-AUC / ~0.20 PR-AUC ceiling
  found repeatedly across 8 prior optimization attempts in this project.