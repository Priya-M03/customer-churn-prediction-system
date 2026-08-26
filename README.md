# Customer Churn Prediction — Telecom, 1M Records

Hackathon project: predict customer churn for a telecom provider using a 1,000,000-row,
32-column subscriber dataset. **Day 1** covers dataset loading, validation, EDA,
data-quality analysis, preprocessing, feature engineering, and train/validation/test
preparation. Two models are built on top of the Day-1 data so far: a tuned **XGBoost**
classifier (see [XGBoost Model](#xgboost-model)) and a tuned **Decision Tree** classifier
(see [Decision Tree Model](#decision-tree-model)), evaluated identically for comparison.

Dataset: [Customer Churn Prediction Dataset 1M](https://www.kaggle.com/datasets/isandeep06/customer-churn-prediction-dataset-1m) (Kaggle, CC0-1.0)

## Project structure

```
customer-churn-prediction/
├── data/
│   ├── raw/              # customer_churn_1M.csv (downloaded via Kaggle API)
│   ├── processed/        # train/validation/test — CSV (readable) + npz (ML-ready)
│   └── sample/           # (reserved for future small samples)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb   # executed EDA walkthrough, calls into src/
│   ├── 02_xgboost.ipynb             # executed XGBoost walkthrough, calls into src/models/
│   └── 03_decision_tree.ipynb       # executed Decision Tree walkthrough, calls into src/models/
├── src/
│   ├── config.py             # RANDOM_STATE, paths, split ratios, sanity bounds
│   ├── data_loader.py        # auto-detects raw CSV, loads with memory-efficient dtypes
│   ├── validation.py         # shape/duplicates/missingness/dtype/target reports
│   ├── feature_engineering.py# date decomposition + engineered ratio features
│   ├── preprocessing.py      # ColumnTransformer, stratified split, artifact saving
│   └── models/
│       ├── common.py                  # shared .npz loading + metrics helpers (both models)
│       ├── plotting.py                # shared confusion/ROC/PR/calibration/top-K plots
│       ├── xgboost_train.py           # baseline + controlled hyperparameter search
│       ├── xgboost_evaluate.py        # threshold, top-K, calibration, final test eval
│       ├── xgboost_predict.py         # reusable prediction fn + feature importance
│       ├── xgboost_benchmark.py       # training/prediction throughput + memory
│       ├── decision_tree_train.py     # baseline + search + overfitting gap tracking
│       ├── decision_tree_evaluate.py  # threshold, top-K, calibration, tree structure, final test eval
│       ├── decision_tree_predict.py   # reusable prediction fn + feature importance
│       └── decision_tree_benchmark.py # training/prediction throughput + memory
├── reports/
│   ├── eda/                  # saved CSV/JSON/PNG reports from validation + EDA
│   └── models/                # XGBoost + Decision Tree metrics, plots, reports
├── models/
│   ├── preprocessor.joblib          # fitted ColumnTransformer (fit on train split only)
│   ├── xgboost_baseline.joblib      # baseline model
│   ├── xgboost_final.joblib         # tuned model (raw, uncalibrated booster)
│   ├── xgboost_final_calibrated.joblib  # deployed model (isotonic-calibrated wrapper)
│   ├── xgboost_feature_names.json
│   ├── xgboost_baseline_metadata.json
│   ├── xgboost_metadata.json        # full record: params, threshold, calibration, test metrics
│   ├── decision_tree_baseline.joblib
│   ├── decision_tree_final.joblib             # tuned model (raw, uncalibrated tree)
│   ├── decision_tree_final_calibrated.joblib  # deployed model (isotonic-calibrated wrapper)
│   ├── decision_tree_feature_names.json
│   ├── decision_tree_baseline_metadata.json
│   ├── decision_tree_metadata.json  # full record: params, threshold, calibration, test metrics
│   └── decision_tree_structure.json # depth/node/leaf counts of the final tree
└── tests/
    ├── test_pipeline.py       # lightweight Day-1 tests on a synthetic sample
    ├── test_xgboost.py        # lightweight XGBoost tests on a synthetic sample
    └── test_decision_tree.py  # lightweight Decision Tree tests on a synthetic sample
```

## Reproduce the pipeline

```bash
pip install -r requirements.txt
python -m src.preprocessing
```

This loads the full 1,000,000-row dataset, engineers features, performs a stratified
70/15/15 train/validation/test split, fits preprocessing on the training split only,
transforms all three splits, and saves every output listed below. Runtime: ~2 minutes on
a standard laptop.

To regenerate the EDA notebook outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_preprocessing.ipynb
```

Run tests (fast — uses a synthetic sample, not the full 1M rows):

```bash
pytest tests/ -v
```

## Dataset statistics

| | |
|---|---|
| Rows | 1,000,000 |
| Columns | 32 (30 features + `customer_id` + `churn`) |
| Duplicate rows | 0 |
| Duplicate `customer_id` values | 0 |
| Missing target values | 0 |
| Churn rate | 9.92% (imbalanced — minority class < 20%) |

## Missing-value summary

| Column | Missing % |
|---|---|
| `avg_monthly_gb` | 5.00% |
| `credit_score` | 4.04% |
| `annual_income` | 3.00% |
| `num_complaints` | 2.99% |
| `customer_satisfaction` | 1.99% |

All other columns (including `churn`) have 0 missing values. Strategy: median imputation
for numeric columns with a `SimpleImputer(add_indicator=True)`, which also appends
`*_missing` indicator columns for these five, so missingness itself is preserved as a
usable signal. No categorical columns have missing values in this dataset.

## Feature list

**Numerical (31, includes 9 binary 0/1 service flags treated as numeric passthrough):**
`age`, `annual_income`, `dependents`, `tenure`, `senior_citizen`, `monthlycharges`,
`totalcharges`, `num_services`, `has_phone_service`, `has_internet_service`,
`has_online_security`, `has_online_backup`, `has_device_protection`, `has_tech_support`,
`has_streaming_tv`, `has_streaming_movies`, `customer_satisfaction`, `num_complaints`,
`num_service_calls`, `late_payments`, `avg_monthly_gb`, `days_since_last_interaction`,
`credit_score`, `signup_year`, `signup_month`, `signup_quarter`, `avg_monthly_spend`,
`complaint_per_month`, `service_calls_per_month`, `late_payment_ratio`,
`interaction_recency`

**Categorical (6, one-hot encoded — max cardinality is 5, so no dimensionality
explosion):** `gender`, `education`, `marital_status`, `contract`, `payment_method`,
`paperless_billing`

**Engineered (8, documented with formula + rationale in `src/feature_engineering.py`):**
`signup_year`, `signup_month`, `signup_quarter`, `avg_monthly_spend`,
`complaint_per_month`, `service_calls_per_month`, `late_payment_ratio`,
`interaction_recency`

**Excluded from features:** `customer_id` (identifier, kept alongside every split for
mapping predictions back to customers), `signup_date` (raw datetime — decomposed into
`signup_year/month/quarter` instead, never fed to the ML pipeline directly).

## Train / validation / test sizes

Stratified on `churn`, `RANDOM_STATE = 42`.

| Split | Rows | % |
|---|---|---|
| Train | 700,000 | 70% |
| Validation | 150,000 | 15% |
| Test | 150,000 | 15% |

## Data-quality findings

- 0 duplicate rows, 0 duplicate `customer_id` values.
- 0 rows with impossible/out-of-range values across all checked sanity bounds (age 0–100,
  credit score 300–850, satisfaction 1–9, non-negative charges/tenure/complaints/etc.) —
  see `reports/eda/data_quality_report.csv`.
- IQR-based outlier scan flags low single-digit percentages of extreme-but-plausible
  values in `avg_monthly_gb` (5.94%), `dependents` (4.74%), `days_since_last_interaction`
  (4.70%), `annual_income` (4.63%), `totalcharges` (4.57%) — see
  `reports/eda/outlier_analysis.csv`. Nothing was removed; this is a large realistic
  dataset and extreme values are retained.
- Categorical columns contain only expected values (no free-text corruption).

## Assumptions made

- The target column is `churn` (0/1); no ambiguity found, matched exactly.
- `customer_satisfaction` is on a 1–9 scale in this dataset (not the more common 1–5),
  confirmed from the actual data before setting sanity bounds.
- Binary 0/1 service-flag columns (`has_phone_service`, etc.) are treated as numeric
  passthrough rather than one-hot encoded, since they are already a single binary column
  each — one-hot encoding them would only add redundant columns.
- Outlier threshold uses the standard 1.5×IQR rule; no values were removed based on it,
  per the Day-1 instruction to preserve legitimate extreme values.
- Rows with a missing target would be separated into
  `reports/eda/rows_missing_target.csv` and excluded from splitting — not applicable here
  since 0 such rows exist, but the code path is implemented and tested.

## Problems encountered

- `signup_date` is already parsed to a proper `datetime64` by `data_loader.py`; an early
  version of `process_date_column` mutated the caller's dataframe in place instead of
  copying it, which silently caused engineered-feature columns to appear "missing" when
  diffed against the original dataframe. Fixed by always copying before mutating.
- Notebook file was initially written without explicit UTF-8 encoding, which corrupted
  em-dash characters in markdown cells on Windows. Fixed by writing with
  `encoding='utf-8'`.

## Exact command to reproduce (Day 1)

```bash
kaggle datasets download -d isandeep06/customer-churn-prediction-dataset-1m -p data/raw --unzip
pip install -r requirements.txt
python -m src.preprocessing
```

---

## XGBoost Model

**⭐ Final hackathon model:** `models/xgboost_hackathon_final_calibrated.joblib` (threshold 0.135).
This is the sixth and final optimization pass on this model — a small, genuine improvement over
the sections below (test ROC-AUC 0.6862, PR-AUC 0.2031, F1 0.2707, vs. 0.6851/0.2017/0.2697
originally), adopted after a signal audit, feature-selection experiment, and a focused
20-configuration search found it to be the strongest scientifically valid configuration for this
dataset. Full report: `reports/models/XGBOOST_FINAL_REPORT.md`. Everything below documents the
path that led here and remains accurate for that earlier stage of the model.

**Purpose:** binary churn classifier built on the Day-1 processed dataset
(`data/processed/{train,validation,test}.npz` — 700k/150k/150k rows, 57 features, 9.92% churn
rate, feature order verified identical across all three splits before training).

### Training process

1. **Baseline** — fixed starting-point hyperparameters (`n_estimators=300`,
   `learning_rate=0.05`, `max_depth=6`, `tree_method="hist"`), trained on the training split
   with early stopping (`early_stopping_rounds=30`) against the validation split. 6.90s.
2. **Controlled hyperparameter search** — 15 randomly sampled candidates (not exhaustive grid,
   not cross-validation) over `max_depth`, `learning_rate`, `min_child_weight`, `subsample`,
   `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda`. Each candidate fit on training only,
   early-stopped and scored on validation. All 15 logged to
   `reports/models/xgboost_hyperparameter_results.csv`.
3. **Final model** — the winning candidate's already-fitted booster is used directly (no
   separate retrain step, since it was already fit train-only with validation-only early
   stopping).

### Class imbalance strategy

`scale_pos_weight = negatives / positives`, computed from the actual training labels
(**9.0779**, not hardcoded) — passed to XGBoost's loss weighting. SMOTE/oversampling was not
used; not justified for a 1M-row dataset with this level of imbalance (~10%), and would add
synthetic-row generation cost for uncertain benefit.

### Evaluation metrics

Optimization targeted **PR-AUC** first (not accuracy) — with churn at ~10% of the data and the
actual business goal being "find likely churners," raw accuracy is a poor optimization target
(predicting "no churn" for everyone would already score ~90% accuracy). Selection ranking:
PR-AUC → F2 → Recall → ROC-AUC → Precision → training time.

Threshold-independent (ROC-AUC, PR-AUC) vs. threshold-dependent (everything else, shown at the
deployed threshold of 0.1325 — see Threshold Selection below):

| | Baseline (val) | Optimized (val) | Final (test) |
|---|---|---|---|
| ROC-AUC | 0.6898 | 0.6906 | 0.6851 |
| PR-AUC | 0.2097 | 0.2113 | 0.2017 |
| Precision | 0.1614 | 0.1607 | 0.2010 |
| Recall | 0.6410 | 0.6484 | 0.4098 |
| F1 | 0.2578 | 0.2576 | 0.2697 |
| F2 | 0.4020 | 0.4035 | 0.3393 |
| Accuracy | 0.6338 | — | 0.7798 |

Hyperparameter tuning moved every metric only marginally — an honest finding indicating this
dataset's churn signal is intrinsically weak rather than left on the table by under-tuning.
This was independently verified with a follow-up robustness check (much larger training
budgets — up to 5,000 boosting rounds, depth up to 10, finer histogram bins — plus testing
whether `scale_pos_weight` itself was capping ranking metrics): the best result found was
PR-AUC 0.2115, 0.0002 above the original search, confirming the ceiling is real and not an
under-sized search. Full detail: `reports/models/xgboost_report.md`.

### Calibration

`scale_pos_weight` training left raw probabilities badly miscalibrated (mean predicted
probability 0.4576 vs. an actual churn rate of 0.0992). Isotonic calibration, fit on half the
validation set and evaluated on the other (disjoint) half, cut Brier score by **61.94%**
(0.2226 → 0.0847) — comfortably over the 2% adoption bar, so the calibrated model
(`models/xgboost_final_calibrated.joblib`) is what's actually deployed for predictions.

### Threshold selection

Calibration was decided *before* threshold tuning — the threshold otherwise gets tuned on a
probability scale that's discarded once calibration is applied. Swept 0.10–0.80 in steps of
0.05 on the deployed (calibrated) model's validation probabilities
(`reports/models/xgboost_threshold_analysis.csv`).

**F2-optimal threshold: 0.10** — maximizes F2 (0.4042) among swept values, weighting recall
above precision on the assumption that retention outreach is cheap relative to a missed churner.
At this threshold: 62.7% accuracy, 65.2% recall (catches ~65% of actual churners).

**Accuracy-constrained threshold: 0.125** — a fine sweep (step 0.005) found this as the minimal
threshold clearing a 70%+ accuracy requirement on validation (74.2% accuracy, 48.2% recall).

**Deployed threshold: 0.1325 (F1-maximizing)** — after feedback that precision (18.8%) and F1
(0.2703) at 0.125 were still too low, a finer sweep (step 0.0025) directly maximized F1 instead
of just accuracy. **0.1325** improves accuracy, precision, *and* F1 simultaneously versus 0.125
— not just one metric at the expense of others.

**The full trade-off, on the test set:**

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.10 (F2-optimal) | 62.4% | 15.8% | 64.5% | 0.2540 |
| 0.125 (accuracy-constrained) | 74.3% | 18.8% | 47.9% | 0.2696 |
| **0.1325 (deployed, F1-maximizing)** | **78.0%** | **20.1%** | **41.0%** | **0.2697** |

This is a genuine, three-way improvement over 0.125 (accuracy, precision, F1 all up) — but not a
free win over the original F2-optimal threshold: recall drops from ~64-65% to ~41%, meaning the
deployed model now misses substantially more actual churners in exchange for a more balanced,
higher-precision model. F1 cannot go materially higher via threshold choice alone — 0.1325 is
the peak of the sweep — because the precision-recall trade-off is bounded by the model's PR-AUC
(~0.20; see the robustness check above). Full trade-off documented in
`reports/models/xgboost_report.md` so any of the three thresholds can be revisited.

### Top-K capture

| Top-K % | Capture rate |
|---|---|
| 5% | 15.1% |
| 10% | 25.1% |
| 20% | 40.9% |
| 25% | 47.6% |

Targeting the top 20% of customers by predicted probability captures ~41% of actual churners,
about 2x what random 20% targeting would capture — the most directly actionable output for a
retention campaign. Full table + chart: `reports/models/xgboost_top_k_capture.{csv,png}`.

### Final model

- `models/xgboost_final.joblib` — raw tuned booster (used for native feature importance)
- `models/xgboost_final_calibrated.joblib` — isotonic-calibrated wrapper (used for all
  predictions/deployment)
- `models/xgboost_metadata.json` — full record: params, scale_pos_weight, threshold, calibration
  decision, validation + test metrics
- Top feature by gain: `contract_two_year`, followed by `contract_one_year`,
  `customer_satisfaction`, `contract_month_to_month`, `num_complaints` — all business-plausible,
  no target leakage observed. Full table: `reports/models/xgboost_feature_importance.csv`.

### How to run

```bash
# Baseline
python -m src.models.xgboost_train --mode baseline

# Controlled hyperparameter search + final model
python -m src.models.xgboost_train --mode optimize

# Threshold optimization, top-K capture, calibration, final test evaluation
python -m src.models.xgboost_evaluate

# Reusable prediction function, feature importance, test-set predictions CSV
python -m src.models.xgboost_predict

# Training/prediction throughput + memory benchmark
python -m src.models.xgboost_benchmark

# Notebook (already executed; re-run if artifacts change)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_xgboost.ipynb

# Tests (Day 1 + XGBoost, all lightweight — no full 1M-row training in pytest)
pytest tests/ -v
```

Full report with every number above and more: `reports/models/xgboost_report.md`.

---

## Decision Tree Model

**Objective:** a second, independent binary churn classifier on the same Day-1 processed
dataset and splits as XGBoost, evaluated identically, for direct comparison. Decision Trees
overfit easily, so this pipeline gives explicit attention to the train-vs-validation
generalization gap rather than just headline validation metrics.

### Model configuration

- **Baseline** (deliberately unconstrained, to demonstrate the overfitting risk):
  `criterion="gini"`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`,
  `class_weight="balanced"`. Result: **train ROC-AUC 1.0000 → validation ROC-AUC 0.5195** — the
  tree memorized the training set (depth 68, 173,167 nodes, 86,584 leaves) and is barely better
  than random on unseen data.
- **Final (tuned):** `criterion="entropy"`, `max_depth=8`, `min_samples_split=2`,
  `min_samples_leaf=20`, `max_features=None`, `ccp_alpha=0`, `class_weight="balanced"`.
  Dramatically smaller (depth 8, 475 nodes, 238 leaves — ~365x fewer nodes than baseline) and
  dramatically better on unseen data.

### Class imbalance strategy

`class_weight="balanced"` (train distribution: 69,459 positives / 630,541 negatives,
negative:positive ratio 9.0779 — identical training data to XGBoost). No SMOTE, no dataset
duplication, per the Day-2 instruction.

### Hyperparameter optimization

Controlled randomized search (not exhaustive grid, not CV), 20 candidates over `criterion`,
`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `ccp_alpha`. Every
candidate's train-vs-validation gap was logged alongside its validation metrics
(`reports/models/decision_tree_hyperparameter_results.csv`) — gaps ranged from -0.0035 to
0.2368 across candidates, and the configuration selected (PR-AUC → F2 → Recall → ROC-AUC →
Precision → generalization gap → training time) has one of the smallest gaps observed
(PR-AUC gap 0.0054), not just the best raw validation score.

| | Baseline (val) | Optimized (val) |
|---|---|---|
| ROC-AUC | 0.5195 | 0.6759 |
| PR-AUC | 0.1039 | 0.1924 |
| Recall | 0.1374 | 0.6578 |
| F2 | 0.1366 | 0.3958 |

### Evaluation

Optimization targeted **PR-AUC** first, same reasoning as XGBoost (churn is ~10% of the data;
raw accuracy rewards predicting "no churn" for everyone).

| | Optimized (val) | Final (test) |
|---|---|---|
| ROC-AUC | 0.6759 | 0.6690 |
| PR-AUC | 0.1924 | 0.1827 |
| Precision | 0.1526 | 0.1503 |
| Recall | 0.6578 | 0.6483 |
| F1 | 0.2478 | 0.2440 |
| F2 | 0.3958 | 0.3898 |
| Brier score (calibrated) | 0.0856 | 0.0860 |

Test tracks validation closely (ROC-AUC 0.6690 vs 0.6759), consistent with the small
generalization gap found during selection. Below XGBoost on every headline metric (XGBoost
test: ROC-AUC 0.6851, PR-AUC 0.2017), as expected for a single tree vs. a boosted ensemble —
see `reports/models/decision_tree_report.md` for the full comparison discussion.

### Threshold selection

Same finding as XGBoost: `class_weight="balanced"` skews raw probabilities away from the true
base rate (mean predicted probability 0.4599 vs. actual 0.0992), so calibration was decided
*before* threshold tuning — otherwise the threshold would be tuned on a probability scale that
gets discarded. **Selected threshold: 0.10** (F2-maximizing among the required 0.10–0.80 sweep).

### Top-K capture

| Top-K % | Capture rate |
|---|---|
| 5% | 14.0% |
| 10% | 23.5% |
| 20% | 39.1% |
| 25% | 45.8% |

Slightly below XGBoost's capture rates at the same K (e.g. 39.1% vs. 40.9% at top-20%), tracking
the modest gap in overall discrimination between the two models.

### Scalability

| Operation | Rows | Time | Throughput |
|---|---|---|---|
| Final training | 700,000 | 8.82s | 79,402 rows/s |
| Prediction (full test set) | 150,000 | 0.0186s | 8,051,703 rows/s |

The tuned tree trains 2x+ faster than its own unconstrained baseline (8.82s vs. 19.59s) and
predicts faster than XGBoost's final model on the same hardware (a single shallow tree does
less work per prediction than a multi-round boosted ensemble).

### How to run

```bash
# Baseline
python -m src.models.decision_tree_train --mode baseline

# Controlled hyperparameter search + final model
python -m src.models.decision_tree_train --mode optimize

# Threshold optimization, top-K capture, calibration, tree structure, final test evaluation
python -m src.models.decision_tree_evaluate

# Reusable prediction function, feature importance, test-set predictions CSV
python -m src.models.decision_tree_predict

# Training/prediction throughput + memory benchmark
python -m src.models.decision_tree_benchmark

# Notebook (already executed; re-run if artifacts change)
jupyter nbconvert --to notebook --execute --inplace notebooks/03_decision_tree.ipynb

# Tests (Day 1 + XGBoost + Decision Tree, all lightweight)
pytest tests/ -v
```

Full report with every number above and more: `reports/models/decision_tree_report.md`.
