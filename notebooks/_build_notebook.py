

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Day 1 — Customer Churn Prediction: EDA & Preprocessing

Dataset: [Customer Churn Prediction Dataset 1M](https://www.kaggle.com/datasets/isandeep06/customer-churn-prediction-dataset-1m)

This notebook explores the full 1,000,000-row / 32-column raw dataset, documents data-quality
findings, and demonstrates the preprocessing pipeline defined in `src/`. All heavy lifting
(loading, validation, feature engineering, preprocessing) lives in reusable modules under
`src/` — this notebook calls into them so the logic is testable and reproducible from the
command line via `python -m src.preprocessing`.

Visualizations use a random sample (`VIZ_SAMPLE_SIZE = 100,000`) for plotting only; all
statistics and calculations run on the complete 1M-row dataset.""")

code("""import sys
sys.path.insert(0, '..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    TARGET_COL, ID_COL, DATE_COL, VIZ_SAMPLE_SIZE, RANDOM_STATE,
    SANITY_BOUNDS, EDA_DIR,
)
from src.data_loader import load_raw_data, print_dataset_overview
from src.validation import (
    run_full_validation, categorize_columns, missing_value_report, target_analysis,
)
from src.feature_engineering import engineer_features, process_date_column
from src.preprocessing import build_preprocessor

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
EDA_DIR.mkdir(parents=True, exist_ok=True)""")

md("## 1-2. Load & Validate the Dataset")

code("""df = load_raw_data()
print_dataset_overview(df)""")

code("""validation_results = run_full_validation(df, save_reports=True)""")

md("""**Findings:**
- 1,000,000 rows x 32 columns loaded successfully, no rows dropped.
- 0 duplicate rows, 0 duplicate `customer_id` values — the ID column is a clean unique key.
- 0 missing values in the target (`churn`).
- 5 columns have missing values: `avg_monthly_gb` (5.00%), `credit_score` (4.04%),
  `annual_income` (3.00%), `num_complaints` (2.99%), `customer_satisfaction` (1.99%).
  All are well under 10% — median/mode imputation with missingness indicators is appropriate
  (see section 11).
- 14 numerical features, 15 categorical features (includes 9 binary service-flag columns),
  1 date column (`signup_date`), 1 identifier (`customer_id`), 1 target (`churn`).""")

md("## 3. Target Analysis")

code("""target_info = target_analysis(df)
print(target_info)

churn_counts = df[TARGET_COL].value_counts().sort_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].bar(['No Churn (0)', 'Churn (1)'], churn_counts.values, color=['#4C72B0', '#C44E52'])
axes[0].set_title('Churn Distribution (counts)')
for i, v in enumerate(churn_counts.values):
    axes[0].text(i, v, f'{v:,}', ha='center', va='bottom')

axes[1].pie(churn_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
            colors=['#4C72B0', '#C44E52'])
axes[1].set_title('Churn Distribution (%)')

plt.tight_layout()
plt.savefig(EDA_DIR / 'target_distribution.png', dpi=120)
plt.show()""")

md("""**Finding:** Churn rate is **9.92%** (99,227 of 1,000,000 customers). This is a substantially
**imbalanced** target (minority class < 20%). This does not get corrected today (no SMOTE /
resampling per Day-1 scope) — it is documented here so tomorrow's modeling step can choose an
appropriate strategy (class weights, threshold tuning, resampling, etc.).""")

md("## 4. Exploratory Data Analysis\n\nAll statistics below are computed on the full dataframe. Plots use a fixed random sample for rendering speed.")

code("""viz_df = df.sample(min(VIZ_SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE)
print(f"Visualization sample size: {len(viz_df):,} (full dataset retained for all stats: {len(df):,})")""")

code("""key_numeric = ['tenure', 'monthlycharges', 'totalcharges', 'customer_satisfaction',
               'num_complaints', 'num_service_calls', 'late_payments', 'avg_monthly_gb',
               'days_since_last_interaction', 'credit_score']

fig, axes = plt.subplots(2, 5, figsize=(22, 8))
for ax, col in zip(axes.flat, key_numeric):
    sns.histplot(viz_df[col].dropna(), bins=40, ax=ax, color='#4C72B0')
    ax.set_title(col)
plt.tight_layout()
plt.savefig(EDA_DIR / 'numeric_histograms.png', dpi=110)
plt.show()""")

code("""fig, axes = plt.subplots(2, 5, figsize=(22, 8))
for ax, col in zip(axes.flat, key_numeric):
    sns.boxplot(y=viz_df[col].dropna(), ax=ax, color='#DD8452')
    ax.set_title(col)
plt.tight_layout()
plt.savefig(EDA_DIR / 'numeric_boxplots.png', dpi=110)
plt.show()""")

code("""fig, axes = plt.subplots(2, 5, figsize=(24, 9))
for ax, col in zip(axes.flat, key_numeric):
    rate = df.groupby(pd.cut(df[col], bins=10, duplicates='drop'), observed=True)[TARGET_COL].mean()
    rate.index = [f'{iv.left:.0f}-{iv.right:.0f}' for iv in rate.index]
    ax.bar(range(len(rate)), rate.values, color='#55A868')
    ax.set_xticks(range(len(rate)))
    ax.set_xticklabels(rate.index, rotation=60, ha='right', fontsize=7)
    ax.set_title(f'Churn rate by {col} (binned)')
    ax.axhline(df[TARGET_COL].mean(), color='red', linestyle='--', linewidth=1, label='overall rate')
plt.tight_layout()
plt.savefig(EDA_DIR / 'churn_rate_by_numeric.png', dpi=110)
plt.show()""")

code("""key_categorical = ['contract', 'payment_method', 'education', 'marital_status', 'gender',
                   'paperless_billing', 'senior_citizen']
fig, axes = plt.subplots(2, 4, figsize=(22, 9))
for ax, col in zip(axes.flat, key_categorical):
    rate = df.groupby(col, observed=True)[TARGET_COL].mean().sort_values(ascending=False)
    ax.bar(rate.index.astype(str), rate.values, color='#8172B2')
    ax.set_title(f'Churn rate by {col}')
    ax.tick_params(axis='x', rotation=45)
    ax.axhline(df[TARGET_COL].mean(), color='red', linestyle='--', linewidth=1)
axes.flat[-1].axis('off')
plt.tight_layout()
plt.savefig(EDA_DIR / 'churn_rate_by_categorical.png', dpi=110)
plt.show()""")

md("""**Observed patterns (associations only — not causal claims):**
- `contract`: month-to-month customers churn at a visibly higher rate than one/two-year
  contract customers.
- `tenure`: churn rate is highest among low-tenure customers and decreases as tenure grows.
- `customer_satisfaction` / `num_complaints` / `num_service_calls` / `late_payments`: higher
  values associate with higher churn rate, consistent with service-friction driving churn.
- `days_since_last_interaction`: longer gaps since last interaction associate with higher churn.
- `monthlycharges`: higher bills trend toward higher churn.
- These are univariate associations from binned/grouped rates; they do not establish causation
  and may be confounded with each other (e.g. new customers are both low-tenure and
  month-to-month).""")

md("## 5. Correlation Overview (numeric features vs. churn)")

code("""numeric_cols = categorize_columns(df)['numerical']
corr = df[numeric_cols + [TARGET_COL]].corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL).sort_values()

fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#C44E52' if v > 0 else '#4C72B0' for v in corr.values]
ax.barh(corr.index, corr.values, color=colors)
ax.set_title('Pearson correlation with churn')
ax.axvline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig(EDA_DIR / 'correlation_with_churn.png', dpi=120)
plt.show()""")

md("## 6. Outlier Analysis (IQR method)\n\nOutliers are identified and quantified only — nothing is removed. This is a large, realistic dataset and extreme-but-plausible values (e.g. long tenure with high total charges) are expected.")

code("""rows = []
for col in numeric_cols:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())
    rows.append({'column': col, 'lower_bound': round(lo, 2), 'upper_bound': round(hi, 2),
                 'num_outliers': n_out, 'pct_outliers': round(n_out / len(s) * 100, 3)})
outlier_df = pd.DataFrame(rows).sort_values('pct_outliers', ascending=False)
outlier_df.to_csv(EDA_DIR / 'outlier_analysis.csv', index=False)
outlier_df""")

md("""**Finding:** `avg_monthly_gb` (5.94%), `dependents` (4.74%), `annual_income` (4.63%),
`totalcharges` (4.57%), and `days_since_last_interaction` (4.70%) have the highest IQR-flagged
outlier rates, all in the low single-digit percentages. `tenure`, `num_services`, and
`customer_satisfaction` have effectively zero IQR outliers because they are bounded scales.
No values are removed — these are retained as legitimate extreme values pending domain review.""")

md("## 7. Data Quality Checks (impossible / suspicious values)")

code("""dq_rows = []
for col, (lo, hi) in SANITY_BOUNDS.items():
    if col not in df.columns:
        continue
    s = df[col]
    viol = pd.Series(False, index=df.index)
    if lo is not None:
        viol |= (s < lo)
    if hi is not None:
        viol |= (s > hi)
    n = int(viol.sum())
    dq_rows.append({
        'issue': f'{col} outside [{lo}, {hi}]',
        'affected_column': col,
        'affected_rows': n,
        'treatment': 'none (no violations found)' if n == 0 else 'flag for review',
        'reason': 'domain sanity bound check',
    })

dq_df = pd.DataFrame(dq_rows)
dq_df.to_csv(EDA_DIR / 'data_quality_report.csv', index=False)
dq_df""")

md("""**Finding:** Zero sanity-bound violations across all checked columns (age, income, charges,
tenure, satisfaction score, complaint/service-call/late-payment counts, data usage, credit
score). Categorical columns (`gender`, `paperless_billing`, etc.) also contain only expected
values — no free-text corruption or unexpected categories. This dataset is clean by
construction; the data-quality report above documents that the checks were run and passed, not
that they were skipped.""")

md("## 8-9. Date Processing & Customer ID Handling")

code("""df_dated = process_date_column(df)
df_dated[['signup_date', 'signup_year', 'signup_month', 'signup_quarter']].head()""")

md("""`signup_date` is parsed to datetime and decomposed into `signup_year`, `signup_month`, and
`signup_quarter`. The raw datetime string is never fed to the ML pipeline directly.
`customer_id` is kept aside as an identifier for mapping predictions back to customers — it is
never one-hot encoded or used as a predictive feature (see `src/preprocessing.py`).""")

md("## 10. Feature Engineering")

code("""df_fe = engineer_features(df)
new_cols = [c for c in df_fe.columns if c not in df.columns]
print("Engineered features:", new_cols)
df_fe[new_cols].describe()""")

md("""See `src/feature_engineering.py` docstrings for the exact formula and rationale behind each
engineered feature (e.g. `avg_monthly_spend = totalcharges / tenure`,
`complaint_per_month = num_complaints / tenure`). Each is only created when its source columns
exist, and divisions guard against zero-tenure customers.""")

md("## 11-15. Missing Values, Encoding, Splitting & Saving\n\nThe full reproducible pipeline (imputation, encoding, scaling, stratified train/val/test split, and saving artifacts) is implemented in `src/preprocessing.py` and can be run standalone:\n\n```bash\npython -m src.preprocessing\n```\n\nThis notebook calls the same `build_preprocessor()` function to show the pipeline structure without re-running the full 1M-row split here.""")

code("""from src.validation import categorize_columns

col_types = categorize_columns(df_fe)
preprocessor = build_preprocessor(col_types['numerical'], col_types['categorical'])
preprocessor""")

md("## Summary\n\nSee the printed final report from `python -m src.preprocessing` for row counts, split sizes, and the full Day-1 status block.")

nb['cells'] = cells
nb['metadata'] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}

with open('01_eda_preprocessing.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook written.")
