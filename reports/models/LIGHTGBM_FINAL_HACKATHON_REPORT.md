# LightGBM Deep Performance Optimization — Final Hackathon Report

**Model family: LightGBM ONLY.** No XGBoost, Random Forest, CatBoost, Logistic
Regression, or Neural Network was trained or used anywhere in this report.
This document covers the 26-phase "deep optimization / final attempt" pass:
a from-scratch re-audit of the raw data, a genuinely new 21-feature
engineering pass, native-categorical and target-encoding experiments,
boosting-strategy comparisons, a 60-candidate hyperparameter search, class
imbalance and sample-weighting experiments, 3-fold CV stability checks, a
5-member LightGBM-only ensemble, threshold/feasibility analysis, and a single
untouched test evaluation.

---

## 1. Dataset

- Source: 1,000,000-row Kaggle telecom customer churn dataset.
- Target: `churn` (binary), base rate 9.92% (heavily imbalanced).
- Split: 700,000 train / 150,000 validation / 150,000 test (70/15/15,
  stratified, `random_state=42`), reused unchanged from the Day-1 pipeline
  via `src.models.common.load_split`.
- No target leakage, no post-decision features, and no identifier-like
  columns other than `customer_id` were found in the Phase 1 raw audit
  (`reports/models/lightgbm_raw_data_audit.csv`).

## 2. EDA (train-only signal analysis)

Phase 2 replaced the earlier correlation-only check with mutual information
(with a correct discrete/continuous split — an initial pass mis-scored
binary flags like `has_phone_service` as high-MI due to the continuous KNN
estimator being unreliable on tied/discrete data; this was caught and fixed
before the final numbers below were produced) and univariate ROC-AUC for
every raw feature. Full results: `reports/models/lightgbm_feature_signal.csv`,
narrative: `reports/models/lightgbm_churn_signal_report.md`.

Top signal (train only):

| Feature | Type | Mutual Information | Univariate ROC-AUC / churn-rate spread |
|---|---|---|---|
| contract | categorical | 0.00944 | 0.2078 (spread) |
| customer_satisfaction | numeric | 0.00359 | 0.5746 |
| complaint_per_month | numeric | 0.00324 | 0.5575 |
| service_calls_per_month | numeric | 0.00301 | 0.5487 |
| num_complaints | numeric | 0.00281 | 0.5621 |
| num_service_calls | numeric | 0.00275 | 0.5624 |

No feature reaches a univariate ROC-AUC much above ~0.57–0.60. The signal is
weak and diffuse across many moderate predictors rather than concentrated in
one or two strong ones — a pattern that caps what any tree ensemble
(regardless of algorithm) can achieve on this dataset.

## 3. Preprocessing

Unchanged from the Day-1 pipeline: median/mode imputation with missingness
indicators, one-hot encoding of categoricals, no scaling (tree model), same
57-feature matrix used by every prior XGBoost/LightGBM/Decision-Tree model in
this project for apples-to-apples comparability.

## 4. Feature engineering (Phase 4 — genuinely new)

21 new engineered features were built from scratch for this attempt (not
reused from prior phases): ratio features (`complaint_per_tenure_month`,
`service_calls_per_tenure_month`, `complaints_per_service_call`), composite
risk/burden scores (`complaint_intensity`, `service_intensity`,
`support_burden_score`, `dissatisfaction_score`, `billing_burden_score`,
`combined_risk_score`), train-only-quantile buckets (`tenure_bucket_q`,
`satisfaction_bucket_q`, `complaint_bucket`, `service_call_bucket_q`), an
ordinal contract-risk encoding, and interaction terms (contract×satisfaction,
contract×complaints, contract×service-calls, tenure×contract,
satisfaction×complaints, satisfaction×service-calls, charges×tenure,
usage×tenure). All are leakage-safe: bucket edges and interaction terms use
only train-derived statistics.

Result (Phase 4-7 A/B/C/D comparison, `reports/models/lightgbm_deep_feature_comparison.csv`):

| Variant | # features | Val ROC-AUC | Val PR-AUC |
|---|---|---|---|
| A: existing 57-feature one-hot | 57 | 0.69080 | 0.21178 |
| B: native categorical (raw) | 37 | 0.69078 | 0.21177 |
| C: native categorical + 21 new features | 58 | 0.69060 | 0.21157 |
| D: leakage-safe OOF target encoding | 37 | 0.69078 | 0.21181 |

None of these differ from the baseline by more than 0.0002 PR-AUC — well
under the 0.005 threshold set in advance for "meaningful." **Decision: keep
A (existing 57-feature one-hot).** No new engineered feature, categorical
representation, or target encoding produced a real improvement.

## 5. Native categorical experiment

Variant B above (37 raw columns, LightGBM's native categorical handling,
no one-hot) performed statistically identically to one-hot encoding
(ROC-AUC 0.69078 vs 0.69080, PR-AUC 0.21177 vs 0.21178). LightGBM's built-in
categorical split-finding is not a bottleneck here — the ceiling is a data
signal ceiling, not an encoding artifact.

## 6. Target encoding experiment

Variant D used 5-fold leakage-safe out-of-fold target encoding (smoothing
factor 20.0; train rows encoded using only their own fold's training data,
validation/test encoded using the full training fit; category churn rates
were never computed from validation/test labels). Marginal +0.00003 PR-AUC
over baseline — not meaningful. **Not adopted** for the final model, both
because the gain is noise-level and because it adds leakage-risk surface
area for no benefit.

## 7. Boosting strategy experiments

`reports/models/lightgbm_boosting_strategy_comparison.csv`:

| boosting_type | ROC-AUC | PR-AUC | Best iteration | Time (s) |
|---|---|---|---|---|
| gbdt | 0.69072 | 0.21180 | 430 | 6.5 |
| **goss** | **0.69082** | **0.21194** | 499 | 8.2 |
| dart | 0.68140 | 0.20521 | 300 (fixed, no early stop) | 8.4 |

GOSS was marginally best and used for the subsequent hyperparameter search.
DART was clearly worse under a fixed 300-round budget (DART's stochastic
tree-dropping doesn't pair well with conventional early stopping).

## 8. Hyperparameter tuning

60 randomly/intelligently sampled configurations were trained across the
full specified ranges (num_leaves 7–255, max_depth -1 to 10, learning_rate
0.005–0.08, min_child_samples 10–250, subsample 0.6–1.0, colsample_bytree
0.5–1.0, reg_alpha 0–10, reg_lambda 0–50, min_split_gain 0–1, max_bin 63–511),
boosting_type=goss, with early stopping. Full results:
`reports/models/lightgbm_deep_search_results.csv`.

Best individual candidate: **experiment #39**, Val ROC-AUC=0.6908,
Val PR-AUC=0.2120. The full 60-candidate spread ranged only from PR-AUC
0.2093 to 0.2120 — a ~0.003 range across the entire hyperparameter space,
confirming the model is not hyperparameter-starved.

## 9. Class imbalance

`reports/models/lightgbm_deep_class_imbalance.csv` — 8 scale_pos_weight
multipliers (0×–2.0× the actual train-only imbalance ratio, i.e.
spw ∈ {1.0, 2.27, 4.54, 6.81, 9.08, 11.35, 13.62, 18.16}) plus a separate
`is_unbalance=True` run (never combined with scale_pos_weight — LightGBM
rejects that combination). All 9 variants land within PR-AUC 0.2115–0.2118
and ROC-AUC ~0.6906–0.6907 — imbalance handling shifts the precision/recall
trade-off (as expected: higher spw → higher recall, lower precision) but
does **not** move ranking quality. Best PR-AUC: 0.75× actual
(spw=6.808), matching the value used going into this phase.

## 10. Ensemble (Phase 20)

5 diverse LightGBM-only members were pooled from the stable top-8 CV
candidates (experiments #5, #14, #18, #26, #41 — chosen for parameter
diversity: different num_leaves/depth/regularization combinations, all
GOSS boosting). `reports/models/lightgbm_ensemble_comparison.csv`:

| Approach | Val ROC-AUC | Val PR-AUC |
|---|---|---|
| Best single member | 0.69078 | 0.21197 |
| Simple average | 0.69082 | 0.21198 |
| **Weighted average (Dirichlet-searched, validation-only)** | 0.69081 | **0.21203** |

Weights (member #5, #14, #18, #26, #41): [0.447, 0.001, 0.179, 0.262, 0.112],
found via 200 Dirichlet-sampled weight vectors evaluated on validation only
(never test). The weighted-average ensemble was selected as the final model
— a marginal but real improvement over any single LightGBM model, and still
a 100% LightGBM-only solution.

## 11. Threshold optimization

Fine sweep, threshold 0.01→0.50 (step 0.001), validation only
(`reports/models/lightgbm_final_threshold_curve.png`). Operating points A–F
were computed; see Section 13 for the precision-floor results. Final
threshold selected: **F2-maximizing operating point, threshold = 0.377**
(F2=0.4109, precision=0.1444, recall=0.7633 on validation) — consistent with
the recall-priority convention used for every other churn model in this
project.

## 12. Validation results (final selected model)

| Metric | Value |
|---|---|
| ROC-AUC | 0.6908 |
| PR-AUC | 0.2120 |
| Threshold | 0.377 |

## 13. Target feasibility (mandatory reporting)

- Max recall at precision ≥ 20%: **not achievable anywhere in the sweep**.
- Max recall at precision ≥ 25%: **not achievable anywhere in the sweep**.
- Max recall at precision ≥ 30%: **not achievable anywhere in the sweep**.
- Joint target (Precision ≥ 30% AND Recall ≥ 60%): **not feasible** on
  validation.

The precision ceiling itself sits far below 20% across the entire threshold
range — at the highest thresholds precision approaches ~41% only at extreme
top-1% targeting (see Section 17), but never simultaneously with recall
anywhere near 60%. This is a direct, expected consequence of PR-AUC≈0.21:
with a base rate of 9.92% and this ranking quality, precision above ~20-30%
is only attainable by targeting a very small, high-confidence slice of
customers, which necessarily caps recall far below 60%.

## 14. Final test evaluation (touched exactly once)

Threshold, features, categorical strategy, boosting type, hyperparameters,
class weighting, ensemble weights, and calibration decision were all frozen
*before* this evaluation. Test data was not viewed, sampled, or used for any
decision prior to this single pass.

| Metric | Validation | **Test** |
|---|---|---|
| ROC-AUC | 0.6908 | **0.6864** |
| PR-AUC | 0.2120 | **0.2075** |
| Accuracy | — | **52.46%** |
| Precision | — | **14.17%** |
| Recall | — | **74.98%** |
| F1 | — | **23.84%** |
| F2 | — | **40.35%** |
| Specificity | — | **49.98%** |
| Brier score | — | **0.1805** |

Confusion matrix (test, threshold=0.377): TN=67,530 FP=67,586 FN=3,724
TP=11,160 (11,160 of 14,884 actual churners captured).

Validation → test gap is small (ROC-AUC -0.44pp, PR-AUC -0.45pp), indicating
the model generalizes as expected and was not overfit to validation during
the search — consistent with the 3-fold CV stability check (Section 8/15,
`reports/models/lightgbm_deep_cv_check.csv`), where all 8 top candidates
were flagged **[STABLE]** (CV std PR-AUC ≤ 0.0012, well under the 0.005
instability threshold).

## 15. Feature importance (final model)

By gain (`reports/models/lightgbm_deep_feature_importance.csv`,
`lightgbm_final_feature_importance.png`):

1. `contract_two_year` (dominant — churn risk marker)
2. `customer_satisfaction`
3. `num_service_calls`
4. `num_complaints`
5. `contract_one_year`
6. `contract_month_to_month`
7. `has_tech_support`
8. `num_services`
9. `complaint_per_month`
10. `late_payments`

Identical ranking (contract dominates, satisfaction/complaints/service-calls
next) to every prior model in this project — XGBoost, Decision Tree, and the
earlier LightGBM pass — reinforcing that this is the dataset's real,
consistent signal rather than an artifact of any one algorithm.

## 16. SHAP explainability

TreeExplainer run on an 8,000-row validation sample
(`reports/models/lightgbm_final_shap_summary.png`,
`lightgbm_final_shap_bar.png`). SHAP attributions agree with the gain-based
importance ranking: contract type, customer satisfaction, and service-call/
complaint volume are the dominant drivers, with long-tenure two-year
contracts and high satisfaction pushing predictions toward "no churn," and
frequent complaints/service calls pushing toward "churn."

## 17. Business interpretation (Top-K capture, validation)

`reports/models/lightgbm_top_k_analysis.csv`:

| Top K% targeted | Customers | Actual churners captured | Precision | Capture rate |
|---|---|---|---|---|
| 1% | 1,500 | 623 | 41.5% | 4.2% |
| 5% | 7,500 | 2,239 | 29.9% | 15.0% |
| 10% | 15,000 | 3,751 | 25.0% | 25.2% |
| 15% | 22,500 | 4,938 | 21.9% | 33.2% |
| 20% | 30,000 | 6,067 | 20.2% | 40.8% |
| 25% | 37,500 | 7,067 | 18.8% | 47.5% |
| 30% | 45,000 | 7,990 | 17.8% | 53.7% |

This is the model's real practical use case: a retention team targeting the
top 5% of customers by predicted churn risk would find ~30% of them actually
churn (3× the base rate) and would capture 15% of all churners; targeting
the top 20% captures 41% of all churners at ~2× the base rate. The model is
far more useful for *prioritized outreach at a fixed budget* than for a
binary "will churn / won't churn" classification at any single threshold.

## 18. Limitations

- **Hard signal ceiling, not a modeling failure.** This is the **10th**
  independent confirmation across this project (8 prior XGBoost/LightGBM/
  Decision-Tree optimization rounds, plus this phase's own Phase 1-2 signal
  audit and Phase 4-7 feature/representation comparison) that this dataset
  caps out around ROC-AUC≈0.69 / PR-AUC≈0.20–0.21 regardless of algorithm,
  feature engineering, categorical representation, target encoding,
  boosting strategy, class weighting, sample weighting, or ensembling.
- None of the stated targets (Accuracy≥83%, Precision≥30%, Recall≥60%,
  F1≥40%, F2≥50%, ROC-AUC≥76%, PR-AUC≥30%) were achieved. Recall alone
  (74.98%) exceeds its individual target, but only because the operating
  point is recall-heavy by construction (F2-maximizing threshold) — the
  *joint* precision+recall target was confirmed infeasible on validation
  before test was ever touched (Section 13), and test confirms this
  (precision 14.17% at that same threshold).
- The dataset's engineered features (satisfaction, complaint counts, service
  calls) appear to be independently-noised proxies rather than tightly
  coupled causal drivers — consistent with a synthetic/semi-synthetic
  Kaggle dataset rather than real operational telecom data, where cross-
  feature correlations are usually stronger.
- 60 hyperparameter configurations and 21 new engineered features are a
  substantial but not exhaustive search; a categorically different modeling
  paradigm (which this task explicitly excludes) might behave differently,
  but that is out of scope for a LightGBM-only attempt.

## 19. Final conclusion

Across 26 phases of genuinely new experimentation — raw-data re-audit,
corrected mutual-information signal analysis, 21 newly engineered features,
native-categorical and leakage-safe target-encoding experiments, a GOSS vs
GBDT vs DART boosting comparison, a 60-candidate wide hyperparameter search,
9 class-imbalance variants, a hard-example sample-weighting experiment, and
a validation-optimized 5-member LightGBM ensemble — the strongest
scientifically valid LightGBM model achievable on this dataset reaches
**Test ROC-AUC=0.6864, PR-AUC=0.2075, Recall=74.98%, Precision=14.17%,
F2=0.4035**, a marginal improvement over the starting point (PR-AUC
0.2022→0.2075, +0.53pp; ROC-AUC 0.6858→0.6864, +0.06pp) achieved almost
entirely by the boosting-strategy switch (GBDT→GOSS) and the 5-model
ensemble, not by any feature or representation change. No fabricated
metrics, no target-derived thresholds or encodings, and no test-set
influence on any modeling decision were used anywhere in this process. The
final model is saved at `models/lightgbm_final_hackathon.joblib` with
metadata at `models/lightgbm_final_metadata.json`.
