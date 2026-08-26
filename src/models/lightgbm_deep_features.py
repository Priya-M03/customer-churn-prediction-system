"""Phases 4-7 of the LightGBM deep optimization: a genuinely new set of
engineered features (composite risk/engagement scores and quantile-based
buckets, methodologically distinct from the 24 features already rejected in
an earlier pass), a native-categorical + engineered-features comparison,
and a leakage-safe out-of-fold target-encoding experiment.

Run standalone with:
    python -m src.models.lightgbm_deep_features

Leakage discipline:
- All bucket/quantile cutoffs are computed on TRAIN ONLY and reused for
  validation/test (identical pattern to Day-1 preprocessing).
- Target encoding is computed strictly out-of-fold on train (each row's
  encoding uses only OTHER training folds, never its own row or any
  validation/test row); validation and test encodings use the encoding
  fitted on the FULL training set, never their own labels.
"""

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from src.config import ID_COL, RANDOM_STATE, TARGET_COL
from src.models.common import threshold_independent_metrics
from src.models.lightgbm_model import CATEGORICAL_COLS, REPORTS_MODELS_DIR, load_native_split, load_native_splits, load_readable
from src.models.common import load_split

FIXED_CONFIG = dict(
    objective="binary", metric="average_precision", boosting_type="gbdt",
    random_state=RANDOM_STATE, n_jobs=-1, n_estimators=800, learning_rate=0.03,
    num_leaves=31, max_depth=3, min_child_samples=75, subsample=0.9,
    colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1, scale_pos_weight=6.8084,
)
EARLY_STOPPING_ROUNDS = 50

# Ordinal contract risk: month-to-month is highest churn risk, two-year lowest,
# consistent with every importance ranking in this project.
CONTRACT_RISK_ORDINAL = {"two_year": 0, "one_year": 1, "month_to_month": 2}


# ---------------------------------------------------------------------------
# Phase 4-5: new engineered features
# ---------------------------------------------------------------------------

NEW_FEATURE_DOC = {
    "monthly_charge_per_tenure_month": "monthlycharges / (tenure+1) - current bill relative to relationship length (distinct from Day-1's totalcharges/tenure).",
    "complaint_intensity": "num_complaints / (tenure/12 + 1) - complaints per YEAR of tenure (distinct scaling from Day-1's per-month complaint_per_month).",
    "service_intensity": "num_service_calls / (tenure/12 + 1) - service calls per year of tenure.",
    "customer_engagement_score": "sum of num_services + 6 optional-service flags - breadth of product engagement.",
    "support_burden_score": "num_complaints + num_service_calls + late_payments - combined friction indicator.",
    "dissatisfaction_score": "(9 - customer_satisfaction) + num_complaints + late_payments - weighted dissatisfaction composite.",
    "billing_burden_score": "monthlycharges / (annual_income/12 + 1) * 100 - bill as a percentage of monthly income (affordability).",
    "combined_risk_score": "dissatisfaction_score + support_burden_score - customer_engagement_score - net composite risk indicator.",
    "tenure_bucket_q": "train-quantile-based tenure bucket (quartiles), distinct from Day-1's fixed-month buckets.",
    "satisfaction_bucket_q": "train-quantile-based satisfaction bucket (quartiles).",
    "complaint_bucket": "0 / 1 / 2+ complaints, train-frequency-based bucket.",
    "service_call_bucket_q": "train-quantile-based service-call bucket (quartiles).",
    "contract_risk_ordinal": "ordinal encoding of contract risk (0=two_year, 1=one_year, 2=month_to_month).",
    "tenure_contract_interaction": "tenure_bucket_q (ordinal) * contract_risk_ordinal.",
    "satisfaction_complaint_interaction": "(9-customer_satisfaction) * num_complaints.",
    "satisfaction_service_call_interaction": "(9-customer_satisfaction) * num_service_calls.",
    "contract_satisfaction_interaction": "contract_risk_ordinal * (9-customer_satisfaction).",
    "contract_complaints_interaction": "contract_risk_ordinal * num_complaints.",
    "contract_service_calls_interaction": "contract_risk_ordinal * num_service_calls.",
    "charges_tenure_interaction": "monthlycharges * log1p(tenure) - log-scaled billing-tenure interaction.",
    "usage_tenure_interaction": "avg_monthly_gb * log1p(tenure) - log-scaled usage-tenure interaction.",
}


def compute_train_stats(train_readable: pd.DataFrame) -> dict:
    stats = {
        "customer_satisfaction_median": train_readable["customer_satisfaction"].median(),
        "num_complaints_median": train_readable["num_complaints"].median(),
        "annual_income_median": train_readable["annual_income"].median(),
        "avg_monthly_gb_median": train_readable["avg_monthly_gb"].median(),
        "tenure_quartiles": train_readable["tenure"].quantile([0.25, 0.5, 0.75]).tolist(),
        "satisfaction_quartiles": train_readable["customer_satisfaction"].quantile([0.25, 0.5, 0.75]).tolist(),
        "service_calls_quartiles": train_readable["num_service_calls"].quantile([0.25, 0.5, 0.75]).tolist(),
    }
    return stats


def engineer_new_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    d = df.copy()
    d["customer_satisfaction"] = d["customer_satisfaction"].fillna(stats["customer_satisfaction_median"])
    d["num_complaints"] = d["num_complaints"].fillna(stats["num_complaints_median"])
    d["annual_income"] = d["annual_income"].fillna(stats["annual_income_median"])
    d["avg_monthly_gb"] = d["avg_monthly_gb"].fillna(stats["avg_monthly_gb_median"])

    out["monthly_charge_per_tenure_month"] = (d["monthlycharges"] / (d["tenure"] + 1)).astype("float32")
    out["complaint_intensity"] = (d["num_complaints"] / (d["tenure"] / 12 + 1)).astype("float32")
    out["service_intensity"] = (d["num_service_calls"] / (d["tenure"] / 12 + 1)).astype("float32")

    optional_service_cols = ["has_online_security", "has_online_backup", "has_device_protection",
                              "has_tech_support", "has_streaming_tv", "has_streaming_movies"]
    out["customer_engagement_score"] = (d["num_services"] + d[optional_service_cols].sum(axis=1)).astype("float32")
    out["support_burden_score"] = (d["num_complaints"] + d["num_service_calls"] + d["late_payments"]).astype("float32")
    out["dissatisfaction_score"] = ((9 - d["customer_satisfaction"]) + d["num_complaints"] + d["late_payments"]).astype("float32")
    out["billing_burden_score"] = (d["monthlycharges"] / (d["annual_income"] / 12 + 1) * 100).astype("float32")
    out["combined_risk_score"] = (out["dissatisfaction_score"] + out["support_burden_score"] - out["customer_engagement_score"]).astype("float32")

    # Bin edges can collide when a quartile lands on a repeated integer value (e.g.
    # num_service_calls has p25==median==1.0) - pd.cut rejects duplicate edges when fixed
    # `labels` are supplied. Using duplicates='drop' + .cat.codes sidesteps that: codes are
    # assigned to whatever distinct bins actually result, still monotonic/leakage-safe since
    # the edges themselves come from TRAIN-only quantiles.
    def _bucket_codes(series: pd.Series, edges: list[float]) -> pd.Series:
        binned = pd.cut(series, bins=edges, duplicates="drop")
        return binned.cat.codes.astype("int8")

    tq = stats["tenure_quartiles"]
    out["tenure_bucket_q"] = _bucket_codes(d["tenure"], [-1, tq[0], tq[1], tq[2], np.inf])
    sq = stats["satisfaction_quartiles"]
    out["satisfaction_bucket_q"] = _bucket_codes(d["customer_satisfaction"], [-1, sq[0], sq[1], sq[2], np.inf])
    out["complaint_bucket"] = _bucket_codes(d["num_complaints"], [-1, 0, 1, np.inf])
    cq = stats["service_calls_quartiles"]
    out["service_call_bucket_q"] = _bucket_codes(d["num_service_calls"], [-1, cq[0], cq[1], cq[2], np.inf])

    out["contract_risk_ordinal"] = d["contract"].map(CONTRACT_RISK_ORDINAL).astype("int8")
    out["tenure_contract_interaction"] = (out["tenure_bucket_q"].astype("float32") * out["contract_risk_ordinal"]).astype("float32")
    out["satisfaction_complaint_interaction"] = ((9 - d["customer_satisfaction"]) * d["num_complaints"]).astype("float32")
    out["satisfaction_service_call_interaction"] = ((9 - d["customer_satisfaction"]) * d["num_service_calls"]).astype("float32")
    out["contract_satisfaction_interaction"] = (out["contract_risk_ordinal"] * (9 - d["customer_satisfaction"])).astype("float32")
    out["contract_complaints_interaction"] = (out["contract_risk_ordinal"] * d["num_complaints"]).astype("float32")
    out["contract_service_calls_interaction"] = (out["contract_risk_ordinal"] * d["num_service_calls"]).astype("float32")
    out["charges_tenure_interaction"] = (d["monthlycharges"] * np.log1p(d["tenure"])).astype("float32")
    out["usage_tenure_interaction"] = (d["avg_monthly_gb"] * np.log1p(d["tenure"])).astype("float32")

    return out


def _fit_eval(X_train, y_train, X_val, y_val, config: dict, categorical_feature=None, label: str = "") -> dict:
    model = LGBMClassifier(**config, verbose=-1)
    start = time.perf_counter()
    fit_kwargs = dict(eval_set=[(X_val, y_val)], callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    if categorical_feature is not None:
        fit_kwargs["categorical_feature"] = categorical_feature
    model.fit(X_train, y_train, **fit_kwargs)
    elapsed = time.perf_counter() - start

    prob = model.predict_proba(X_val)[:, 1]
    pred = (prob >= 0.5).astype(int)
    ti = threshold_independent_metrics(y_val, prob)
    row = {
        "label": label, "n_features": X_train.shape[1],
        "roc_auc": ti["roc_auc"], "pr_auc": ti["pr_auc"],
        "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
        "f1": fbeta_score(y_val, pred, beta=1, zero_division=0),
        "f2": fbeta_score(y_val, pred, beta=2, zero_division=0),
        "best_iteration": model.best_iteration_, "training_time": elapsed,
    }
    print(f"{label}: n_features={row['n_features']} best_iter={row['best_iteration']} "
          f"time={elapsed:.1f}s roc_auc={row['roc_auc']:.4f} pr_auc={row['pr_auc']:.4f}")
    return row


# ---------------------------------------------------------------------------
# Phase 7: leakage-safe out-of-fold target encoding
# ---------------------------------------------------------------------------

def out_of_fold_target_encoding(train_readable: pd.DataFrame, val_readable: pd.DataFrame,
                                 test_readable: pd.DataFrame, n_folds: int = 5, smoothing: float = 20.0):
    """For every categorical column, produce a target-encoded column.
    TRAIN rows get an out-of-fold encoding (each fold's rows encoded using
    only the OTHER folds' training data). VALIDATION/TEST rows get the
    encoding fit on the FULL training set. No validation/test label is ever
    used to compute an encoding."""
    global_mean = train_readable[TARGET_COL].mean()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    train_encoded = pd.DataFrame(index=train_readable.index)
    val_encoded = pd.DataFrame(index=val_readable.index)
    test_encoded = pd.DataFrame(index=test_readable.index)

    for col in CATEGORICAL_COLS:
        oof_col = np.zeros(len(train_readable), dtype="float32")
        for tr_idx, ho_idx in skf.split(train_readable, train_readable[TARGET_COL]):
            fold_train = train_readable.iloc[tr_idx]
            stats = fold_train.groupby(col)[TARGET_COL].agg(["mean", "count"])
            smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / (stats["count"] + smoothing)
            oof_col[ho_idx] = train_readable.iloc[ho_idx][col].map(smoothed).fillna(global_mean).to_numpy()
        train_encoded[f"{col}_target_enc"] = oof_col

        # Full-train-fitted encoding for validation/test (train-only, no val/test labels used).
        full_stats = train_readable.groupby(col)[TARGET_COL].agg(["mean", "count"])
        full_smoothed = (full_stats["mean"] * full_stats["count"] + global_mean * smoothing) / (full_stats["count"] + smoothing)
        val_encoded[f"{col}_target_enc"] = val_readable[col].map(full_smoothed).fillna(global_mean).astype("float32")
        test_encoded[f"{col}_target_enc"] = test_readable[col].map(full_smoothed).fillna(global_mean).astype("float32")

    return train_encoded, val_encoded, test_encoded


def run():
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("PHASE 4-5: NEW ENGINEERED FEATURES")
    print("=" * 60)
    print(f"Designing {len(NEW_FEATURE_DOC)} new features (distinct from the 24 already rejected):")
    for name, doc in NEW_FEATURE_DOC.items():
        print(f"  {name}: {doc}")

    train_readable = load_readable("train")
    val_readable = load_readable("validation")
    test_readable = load_readable("test")
    stats = compute_train_stats(train_readable)

    train_new = engineer_new_features(train_readable, stats)
    val_new = engineer_new_features(val_readable, stats)
    print(f"\nEngineered {train_new.shape[1]} new feature columns.")

    # Quality check.
    nan_count = train_new.isna().sum().sum()
    inf_count = np.isinf(train_new.select_dtypes(include=[np.number]).to_numpy()).sum()
    print(f"Quality check: NaN={nan_count} (must be 0), Inf={inf_count} (must be 0)")
    assert nan_count == 0 and inf_count == 0

    print("\n" + "=" * 60)
    print("PHASE 6: REPRESENTATION COMPARISON (A: one-hot, B: native cat, C: native cat + new features)")
    print("=" * 60)

    current_train = load_split("train")
    current_val = load_split("validation")
    row_a = _fit_eval(current_train.X, current_train.y, current_val.X, current_val.y, FIXED_CONFIG,
                       label="A: existing 57-feature one-hot")

    native_train, native_val, native_test = load_native_splits()
    row_b = _fit_eval(native_train.X, native_train.y, native_val.X, native_val.y, FIXED_CONFIG,
                       categorical_feature=native_train.categorical_features,
                       label="B: native categorical (37 raw features)")

    X_train_c = pd.concat([native_train.X.reset_index(drop=True), train_new.reset_index(drop=True)], axis=1)
    X_val_c = pd.concat([native_val.X.reset_index(drop=True), val_new.reset_index(drop=True)], axis=1)
    row_c = _fit_eval(X_train_c, native_train.y, X_val_c, native_val.y, FIXED_CONFIG,
                       categorical_feature=native_train.categorical_features,
                       label=f"C: native categorical + {train_new.shape[1]} new features")

    print("\n" + "=" * 60)
    print("PHASE 7: LEAKAGE-SAFE OUT-OF-FOLD TARGET ENCODING")
    print("=" * 60)
    train_te, val_te, test_te = out_of_fold_target_encoding(train_readable, val_readable, test_readable)
    print(f"Target-encoded {train_te.shape[1]} categorical columns (5-fold OOF on train, smoothing=20).")

    numeric_cols = [c for c in train_readable.columns if c not in CATEGORICAL_COLS + [ID_COL, TARGET_COL]]
    X_train_d = pd.concat([train_readable[numeric_cols].reset_index(drop=True), train_te.reset_index(drop=True)], axis=1)
    X_val_d = pd.concat([val_readable[numeric_cols].reset_index(drop=True), val_te.reset_index(drop=True)], axis=1)
    row_d = _fit_eval(X_train_d, train_readable[TARGET_COL].to_numpy(), X_val_d, val_readable[TARGET_COL].to_numpy(),
                       FIXED_CONFIG, label="D: numeric + leakage-safe target-encoded categoricals")

    comparison_df = pd.DataFrame([row_a, row_b, row_c, row_d])
    comparison_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_deep_feature_comparison.csv", index=False)
    print(f"\n{comparison_df.to_string(index=False)}")
    print("\nSaved -> reports/models/lightgbm_deep_feature_comparison.csv")

    best_row = comparison_df.loc[comparison_df["pr_auc"].idxmax()]
    baseline_pr_auc = row_a["pr_auc"]
    improvement = best_row["pr_auc"] - baseline_pr_auc
    print(f"\nBest: {best_row['label']} (PR-AUC={best_row['pr_auc']:.4f}, delta vs A={improvement:+.4f})")
    meaningful = improvement > 0.005
    print(f"Decision: {'ADOPT ' + best_row['label'] if meaningful else 'KEEP A (existing 57-feature one-hot) - no meaningful gain'}")

    return {
        "comparison_df": comparison_df, "meaningful_improvement": meaningful,
        "best_label": best_row["label"], "train_new": train_new, "val_new": val_new,
        "stats": stats,
    }


if __name__ == "__main__":
    run()
