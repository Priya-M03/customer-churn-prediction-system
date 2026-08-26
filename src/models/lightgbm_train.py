"""LightGBM training pipeline: baseline (both feature representations),
class-imbalance experiments, focused hyperparameter search, and a
cross-validation robustness check.

Run standalone with:
    python -m src.models.lightgbm_train

Leakage boundary: every experiment fits on TRAIN only and is scored on
VALIDATION only. The 3-fold CV check re-partitions TRAIN only. TEST is never
loaded in this module.
"""

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from src.config import MODELS_DIR, RANDOM_STATE
from src.models.common import load_split, threshold_independent_metrics
from src.models.lightgbm_model import (
    REPORTS_MODELS_DIR,
    LIGHTGBM_BASELINE_PATH,
    load_native_splits,
)

BASELINE_PARAMS = dict(
    objective="binary", metric="average_precision", boosting_type="gbdt",
    random_state=RANDOM_STATE, n_jobs=-1, n_estimators=500, learning_rate=0.05,
    num_leaves=31, max_depth=-1, min_child_samples=20, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=0, reg_lambda=0,
)
EARLY_STOPPING_ROUNDS = 50


def _fit_eval(X_train, y_train, X_val, y_val, params: dict, categorical_feature=None, label: str = "") -> tuple[dict, lgb.LGBMClassifier]:
    model = lgb.LGBMClassifier(**params, verbose=-1)
    start = time.perf_counter()
    fit_kwargs = dict(
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    if categorical_feature is not None:
        fit_kwargs["categorical_feature"] = categorical_feature
    model.fit(X_train, y_train, **fit_kwargs)
    elapsed = time.perf_counter() - start

    prob = model.predict_proba(X_val)[:, 1]
    pred = (prob >= 0.5).astype(int)
    ti = threshold_independent_metrics(y_val, prob)
    row = {
        "label": label, "roc_auc": ti["roc_auc"], "pr_auc": ti["pr_auc"],
        "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
        "f1": fbeta_score(y_val, pred, beta=1, zero_division=0),
        "f2": fbeta_score(y_val, pred, beta=2, zero_division=0),
        "best_iteration": model.best_iteration_, "training_time": elapsed,
    }
    print(f"{label}: best_iter={row['best_iteration']} time={elapsed:.1f}s "
          f"roc_auc={row['roc_auc']:.4f} pr_auc={row['pr_auc']:.4f} "
          f"recall={row['recall']:.4f} f2={row['f2']:.4f}")
    return row, model


# ---------------------------------------------------------------------------
# Phase 5: baseline, both representations
# ---------------------------------------------------------------------------

def run_baseline_comparison() -> dict:
    print("=" * 60)
    print("PHASE 5: LIGHTGBM BASELINE - REPRESENTATION A vs B")
    print("=" * 60)

    train_a = load_split("train")
    val_a = load_split("validation")
    row_a, model_a = _fit_eval(train_a.X, train_a.y, val_a.X, val_a.y, BASELINE_PARAMS,
                                label="A: 57-feature one-hot (existing)")

    train_b, val_b, _test_b = load_native_splits()
    row_b, model_b = _fit_eval(train_b.X, train_b.y, val_b.X, val_b.y, BASELINE_PARAMS,
                                categorical_feature=train_b.categorical_features,
                                label="B: native categorical (37 raw features)")

    comparison_df = pd.DataFrame([row_a, row_b])
    comparison_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_representation_comparison.csv", index=False)
    print(f"\nSaved -> reports/models/lightgbm_representation_comparison.csv")

    pr_auc_delta = row_b["pr_auc"] - row_a["pr_auc"]
    print(f"PR-AUC delta (B - A): {pr_auc_delta:+.4f}")
    use_native = pr_auc_delta > 0.002  # require a real, non-trivial gain to justify the different representation
    winner = "B (native categorical)" if use_native else "A (57-feature one-hot, existing)"
    print(f"Selected representation for the rest of the pipeline: {winner}")

    joblib_model = model_b if use_native else model_a
    import joblib
    joblib.dump(joblib_model, LIGHTGBM_BASELINE_PATH)
    print(f"Saved baseline model -> {LIGHTGBM_BASELINE_PATH}")

    return {"row_a": row_a, "row_b": row_b, "use_native": use_native,
            "comparison_df": comparison_df}


# ---------------------------------------------------------------------------
# Phase 6: class imbalance
# ---------------------------------------------------------------------------

def run_class_imbalance_experiments(use_native: bool) -> tuple[pd.DataFrame, float]:
    print("\n" + "=" * 60)
    print("PHASE 6: CLASS IMBALANCE EXPERIMENTS")
    print("=" * 60)

    if use_native:
        train, val, _test = load_native_splits()
        X_train, y_train, X_val, y_val = train.X, train.y, val.X, val.y
        cat_features = train.categorical_features
    else:
        train = load_split("train")
        val = load_split("validation")
        X_train, y_train, X_val, y_val = train.X, train.y, val.X, val.y
        cat_features = None

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    actual_ratio = negatives / positives
    print(f"positive_count={positives:,} negative_count={negatives:,} ratio={actual_ratio:.4f}")

    experiments = {
        "A: no weighting": None,
        "B: 1.00x actual": 1.00 * actual_ratio,
        "C: 0.50x actual": 0.50 * actual_ratio,
        "D: 0.75x actual": 0.75 * actual_ratio,
        "E: 1.25x actual": 1.25 * actual_ratio,
        "F: 1.50x actual": 1.50 * actual_ratio,
    }

    rows = []
    for label, spw in experiments.items():
        params = dict(BASELINE_PARAMS)
        if spw is not None:
            params["scale_pos_weight"] = spw
        row, _ = _fit_eval(X_train, y_train, X_val, y_val, params, categorical_feature=cat_features,
                            label=f"{label} (spw={spw})")
        row["scale_pos_weight"] = spw
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_class_weight_experiments.csv", index=False)
    best_row = df.loc[df["pr_auc"].idxmax()]
    print(f"\nBest by validation PR-AUC: {best_row['label']} (PR-AUC={best_row['pr_auc']:.4f})")
    print("Saved -> reports/models/lightgbm_class_weight_experiments.csv")
    return df, best_row["scale_pos_weight"]


# ---------------------------------------------------------------------------
# Phase 7-9: focused hyperparameter search
# ---------------------------------------------------------------------------

PARAM_DISTRIBUTIONS = {
    "num_leaves": [15, 31, 63, 127, 255],
    "max_depth": [-1, 3, 4, 5, 6, 8, 10],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
    "n_estimators": [300, 500, 750, 1000, 1500, 2000],
    "min_child_samples": [10, 20, 30, 50, 75, 100, 150],
    "subsample": [0.65, 0.75, 0.85, 0.95, 1.0],
    "colsample_bytree": [0.60, 0.70, 0.80, 0.90, 1.0],
    "reg_alpha": [0, 0.001, 0.01, 0.1, 0.5, 1, 5],
    "reg_lambda": [0, 0.1, 1, 5, 10, 20],
    "min_split_gain": [0, 0.01, 0.05, 0.1, 0.5],
    "max_bin": [63, 127, 255],
}
N_SEARCH_EXPERIMENTS = 45


def sample_candidates(n_iter: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    seen = set()
    candidates = []
    while len(candidates) < n_iter:
        combo = {k: v[rng.integers(0, len(v))] for k, v in PARAM_DISTRIBUTIONS.items()}
        key = tuple(sorted(combo.items()))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(combo)
    return candidates


def rank_key(row: dict) -> tuple:
    return (row["pr_auc"], row["roc_auc"], row["recall"], row["precision"])


def run_hyperparameter_search(use_native: bool, scale_pos_weight) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print(f"PHASE 7-9: FOCUSED HYPERPARAMETER SEARCH ({N_SEARCH_EXPERIMENTS} experiments)")
    print("=" * 60)

    if use_native:
        train, val, _test = load_native_splits()
        X_train, y_train, X_val, y_val = train.X, train.y, val.X, val.y
        cat_features = train.categorical_features
    else:
        train = load_split("train")
        val = load_split("validation")
        X_train, y_train, X_val, y_val = train.X, train.y, val.X, val.y
        cat_features = None

    candidates = sample_candidates(N_SEARCH_EXPERIMENTS, seed=RANDOM_STATE)
    rows = []
    for i, params in enumerate(candidates):
        full_params = dict(
            objective="binary", metric="average_precision", boosting_type="gbdt",
            random_state=RANDOM_STATE, n_jobs=-1, **params,
        )
        if scale_pos_weight is not None:
            full_params["scale_pos_weight"] = scale_pos_weight

        model = lgb.LGBMClassifier(**full_params, verbose=-1)
        start = time.perf_counter()
        fit_kwargs = dict(eval_set=[(X_val, y_val)],
                           callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        if cat_features is not None:
            fit_kwargs["categorical_feature"] = cat_features
        model.fit(X_train, y_train, **fit_kwargs)
        elapsed = time.perf_counter() - start

        prob = model.predict_proba(X_val)[:, 1]
        pred = (prob >= 0.5).astype(int)
        ti = threshold_independent_metrics(y_val, prob)
        row = {
            "experiment_id": i, **params, "scale_pos_weight": scale_pos_weight,
            "best_iteration": model.best_iteration_,
            "roc_auc": ti["roc_auc"], "pr_auc": ti["pr_auc"],
            "precision": precision_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
            "f1": fbeta_score(y_val, pred, beta=1, zero_division=0),
            "f2": fbeta_score(y_val, pred, beta=2, zero_division=0),
            "training_time": elapsed,
        }
        rows.append(row)
        print(f"  [{i+1}/{N_SEARCH_EXPERIMENTS}] pr_auc={row['pr_auc']:.4f} roc_auc={row['roc_auc']:.4f} "
              f"recall={row['recall']:.4f} f1={row['f1']:.4f} time={elapsed:.1f}s "
              f"iter={row['best_iteration']} params={params}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_hyperparameter_results.csv", index=False)
    print(f"\nSaved {len(df)} experiments -> reports/models/lightgbm_hyperparameter_results.csv")

    best_idx = max(range(len(rows)), key=lambda i: rank_key(rows[i]))
    print(f"\nBest by validation ranking (PR-AUC>ROC-AUC>Recall>Precision): experiment #{rows[best_idx]['experiment_id']}")
    print(json.dumps(rows[best_idx], indent=2, default=str))

    return df


# ---------------------------------------------------------------------------
# Phase 13: CV robustness check on top 5
# ---------------------------------------------------------------------------

def cross_validate_top_candidates(use_native: bool, results_df: pd.DataFrame, top_n: int = 5, n_folds: int = 3) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print(f"PHASE 13: {n_folds}-FOLD CV CHECK ON TOP {top_n} CANDIDATES (train data only)")
    print("=" * 60)

    if use_native:
        train, _val, _test = load_native_splits()
        X_full, y_full = train.X, train.y
        cat_features = train.categorical_features
    else:
        train = load_split("train")
        X_full, y_full = train.X, train.y
        cat_features = None

    param_cols = list(PARAM_DISTRIBUTIONS.keys())
    ranked_idx = results_df.apply(lambda r: rank_key(r), axis=1).sort_values(ascending=False).index[:top_n]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    int_cols = {"num_leaves", "max_depth", "min_child_samples", "max_bin"}
    cv_rows = []
    for rank, idx in enumerate(ranked_idx):
        row = results_df.loc[idx]
        params = {k: (int(row[k]) if k in int_cols else row[k]) for k in param_cols}
        full_params = dict(objective="binary", metric="average_precision", boosting_type="gbdt",
                            random_state=RANDOM_STATE, n_jobs=-1, n_estimators=int(row["best_iteration"]) + 1, **{k: v for k, v in params.items() if k != "n_estimators"})
        if row["scale_pos_weight"] is not None and not pd.isna(row["scale_pos_weight"]):
            full_params["scale_pos_weight"] = row["scale_pos_weight"]

        fold_pr, fold_roc, fold_f1, fold_f2 = [], [], [], []
        for tr_idx, te_idx in skf.split(X_full, y_full):
            if use_native:
                X_tr, X_te = X_full.iloc[tr_idx], X_full.iloc[te_idx]
            else:
                X_tr, X_te = X_full[tr_idx], X_full[te_idx]
            y_tr, y_te = y_full[tr_idx], y_full[te_idx]

            model = lgb.LGBMClassifier(**full_params, verbose=-1)
            fit_kwargs = {"categorical_feature": cat_features} if cat_features is not None else {}
            model.fit(X_tr, y_tr, **fit_kwargs)
            prob = model.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            m = threshold_independent_metrics(y_te, prob)
            fold_pr.append(m["pr_auc"])
            fold_roc.append(m["roc_auc"])
            fold_f1.append(fbeta_score(y_te, pred, beta=1, zero_division=0))
            fold_f2.append(fbeta_score(y_te, pred, beta=2, zero_division=0))

        cv_row = {
            "experiment_id": int(row["experiment_id"]), "validation_rank": rank + 1,
            "single_val_pr_auc": row["pr_auc"], "cv_mean_pr_auc": float(np.mean(fold_pr)), "cv_std_pr_auc": float(np.std(fold_pr)),
            "single_val_roc_auc": row["roc_auc"], "cv_mean_roc_auc": float(np.mean(fold_roc)), "cv_std_roc_auc": float(np.std(fold_roc)),
            "cv_mean_f1": float(np.mean(fold_f1)), "cv_mean_f2": float(np.mean(fold_f2)),
        }
        cv_rows.append(cv_row)
        print(f"  experiment #{cv_row['experiment_id']} (val rank {rank+1}): "
              f"single_val_pr_auc={cv_row['single_val_pr_auc']:.4f} "
              f"cv_mean_pr_auc={cv_row['cv_mean_pr_auc']:.4f}+/-{cv_row['cv_std_pr_auc']:.4f}")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_cv_check.csv", index=False)
    print("Saved -> reports/models/lightgbm_cv_check.csv")
    return cv_df


if __name__ == "__main__":
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_result = run_baseline_comparison()
    with open(MODELS_DIR / "lightgbm_use_native.json", "w") as f:
        json.dump({"use_native": bool(baseline_result["use_native"])}, f)
    class_weight_df, best_spw = run_class_imbalance_experiments(baseline_result["use_native"])
    search_df = run_hyperparameter_search(baseline_result["use_native"], best_spw)
    cv_df = cross_validate_top_candidates(baseline_result["use_native"], search_df)
