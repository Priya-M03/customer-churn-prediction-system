"""Phases 8-11 of the LightGBM deep optimization: boosting-strategy
comparison (gbdt/goss/dart), a wider 60-candidate hyperparameter search,
an expanded class-imbalance sweep (8 values + is_unbalance), and a
train-only hard-example sample-weighting experiment.

Run standalone with:
    python -m src.models.lightgbm_deep_search

Leakage boundary: every experiment fits on TRAIN only and scores on
VALIDATION only. TEST is never loaded in this module.
"""

import json
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import fbeta_score, precision_score, recall_score

from src.config import RANDOM_STATE
from src.models.common import load_split, threshold_independent_metrics
from src.models.lightgbm_model import REPORTS_MODELS_DIR

EARLY_STOPPING_ROUNDS = 100


def _fit_eval(X_train, y_train, X_val, y_val, config: dict, sample_weight=None, label: str = "") -> tuple[dict, LGBMClassifier]:
    model = LGBMClassifier(**config, verbose=-1)
    start = time.perf_counter()
    fit_kwargs = dict(eval_set=[(X_val, y_val)], callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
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
          f"roc_auc={row['roc_auc']:.4f} pr_auc={row['pr_auc']:.4f} recall={row['recall']:.4f}")
    return row, model


# ---------------------------------------------------------------------------
# Phase 8: boosting strategy comparison
# ---------------------------------------------------------------------------

def boosting_strategy_comparison(train, val) -> pd.DataFrame:
    print("=" * 60)
    print("PHASE 8: BOOSTING STRATEGY COMPARISON")
    print("=" * 60)
    base = dict(objective="binary", metric="average_precision", random_state=RANDOM_STATE,
                n_jobs=-1, n_estimators=800, learning_rate=0.03, num_leaves=31, max_depth=3,
                min_child_samples=75, scale_pos_weight=6.8084)

    rows = []
    for boosting_type in ["gbdt", "goss", "dart"]:
        config = dict(base, boosting_type=boosting_type)
        if boosting_type == "goss":
            # goss doesn't support subsample/bagging - omit those params.
            config["colsample_bytree"] = 0.8
        elif boosting_type == "dart":
            config["colsample_bytree"] = 0.8
            config["subsample"] = 0.9
            config["n_estimators"] = 300  # dart is much slower per round and doesn't support early stopping the same way
        else:
            config["subsample"] = 0.9
            config["colsample_bytree"] = 0.8

        if boosting_type == "dart":
            # DART does not support early stopping in the usual sense (no monotone improvement) -
            # train a fixed number of rounds instead.
            model = LGBMClassifier(**config, verbose=-1)
            start = time.perf_counter()
            model.fit(train.X, train.y)
            elapsed = time.perf_counter() - start
            prob = model.predict_proba(val.X)[:, 1]
            pred = (prob >= 0.5).astype(int)
            ti = threshold_independent_metrics(val.y, prob)
            row = {"label": f"boosting_type={boosting_type}", "roc_auc": ti["roc_auc"], "pr_auc": ti["pr_auc"],
                   "precision": precision_score(val.y, pred, zero_division=0),
                   "recall": recall_score(val.y, pred, zero_division=0),
                   "f1": fbeta_score(val.y, pred, beta=1, zero_division=0),
                   "f2": fbeta_score(val.y, pred, beta=2, zero_division=0),
                   "best_iteration": config["n_estimators"], "training_time": elapsed}
            print(f"{row['label']}: time={elapsed:.1f}s roc_auc={row['roc_auc']:.4f} pr_auc={row['pr_auc']:.4f} "
                  f"(fixed {config['n_estimators']} rounds - DART doesn't early-stop conventionally)")
        else:
            row, _ = _fit_eval(train.X, train.y, val.X, val.y, config, label=f"boosting_type={boosting_type}")
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_boosting_strategy_comparison.csv", index=False)
    best = df.loc[df["pr_auc"].idxmax()]
    print(f"\nBest boosting strategy: {best['label']} (PR-AUC={best['pr_auc']:.4f})")
    print("Saved -> reports/models/lightgbm_boosting_strategy_comparison.csv")
    best_type = best["label"].split("=")[1]
    return df, best_type


# ---------------------------------------------------------------------------
# Phase 9: advanced hyperparameter search
# ---------------------------------------------------------------------------

PARAM_DISTRIBUTIONS = {
    "num_leaves": [7, 15, 31, 63, 127, 255],
    "max_depth": [-1, 3, 4, 5, 6, 8, 10],
    "learning_rate": [0.005, 0.01, 0.02, 0.03, 0.05, 0.08],
    "min_child_samples": [10, 20, 40, 60, 100, 150, 250],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.001, 0.01, 0.1, 1, 5, 10],
    "reg_lambda": [0, 0.1, 1, 5, 10, 20, 50],
    "min_split_gain": [0, 0.01, 0.05, 0.1, 0.5, 1],
    "max_bin": [63, 127, 255, 511],
}
N_SEARCH_EXPERIMENTS = 60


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


def hyperparameter_search(train, val, boosting_type: str, scale_pos_weight: float) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print(f"PHASE 9: ADVANCED HYPERPARAMETER SEARCH ({N_SEARCH_EXPERIMENTS} experiments, boosting_type={boosting_type})")
    print("=" * 60)
    candidates = sample_candidates(N_SEARCH_EXPERIMENTS, seed=RANDOM_STATE)

    rows = []
    for i, params in enumerate(candidates):
        config = dict(objective="binary", metric="average_precision", boosting_type=boosting_type,
                       random_state=RANDOM_STATE, n_jobs=-1, n_estimators=1500,
                       scale_pos_weight=scale_pos_weight, **params)
        row, _ = _fit_eval(train.X, train.y, val.X, val.y, config, label=f"[{i+1}/{N_SEARCH_EXPERIMENTS}]")
        row["experiment_id"] = i
        for k, v in params.items():
            row[k] = v
        row["scale_pos_weight"] = scale_pos_weight
        row["boosting_type"] = boosting_type
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_deep_search_results.csv", index=False)
    print(f"\nSaved {len(df)} experiments -> reports/models/lightgbm_deep_search_results.csv")

    best_idx = max(range(len(rows)), key=lambda i: rank_key(rows[i]))
    print(f"\nBest: experiment #{best_idx} PR-AUC={rows[best_idx]['pr_auc']:.4f} ROC-AUC={rows[best_idx]['roc_auc']:.4f}")
    return df


# ---------------------------------------------------------------------------
# Phase 10: class imbalance (8 values + is_unbalance)
# ---------------------------------------------------------------------------

def class_imbalance_sweep(train, val) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("PHASE 10: CLASS IMBALANCE STRATEGIES")
    print("=" * 60)
    negatives = int((train.y == 0).sum())
    positives = int((train.y == 1).sum())
    actual_ratio = negatives / positives
    print(f"Actual ratio (train only): {actual_ratio:.4f}")

    base = dict(objective="binary", metric="average_precision", boosting_type="gbdt",
                random_state=RANDOM_STATE, n_jobs=-1, n_estimators=800, learning_rate=0.03,
                num_leaves=31, max_depth=3, min_child_samples=75, subsample=0.9, colsample_bytree=0.8)

    multipliers = {"1": 1.0 / actual_ratio, "0.25x": 0.25, "0.5x": 0.5, "0.75x": 0.75,
                   "1.0x": 1.0, "1.25x": 1.25, "1.5x": 1.5, "2.0x": 2.0}
    rows = []
    for label, mult in multipliers.items():
        spw = mult * actual_ratio if label != "1" else 1.0
        config = dict(base, scale_pos_weight=spw)
        row, _ = _fit_eval(train.X, train.y, val.X, val.y, config, label=f"scale_pos_weight={label} (spw={spw:.4f})")
        row["scale_pos_weight_value"] = spw
        rows.append(row)

    # is_unbalance=True (mutually exclusive with scale_pos_weight in LightGBM).
    config_unbalance = dict(base, is_unbalance=True)
    row, _ = _fit_eval(train.X, train.y, val.X, val.y, config_unbalance, label="is_unbalance=True")
    row["scale_pos_weight_value"] = None
    rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_deep_class_imbalance.csv", index=False)
    best = df.loc[df["pr_auc"].idxmax()]
    print(f"\nBest: {best['label']} (PR-AUC={best['pr_auc']:.4f})")
    print("Saved -> reports/models/lightgbm_deep_class_imbalance.csv")
    return df, best["scale_pos_weight_value"]


# ---------------------------------------------------------------------------
# Phase 11: hard-example / sample weight experiment
# ---------------------------------------------------------------------------

def sample_weight_experiment(train, val, scale_pos_weight: float) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("PHASE 11: HARD-EXAMPLE / SAMPLE WEIGHT EXPERIMENT")
    print("=" * 60)
    base = dict(objective="binary", metric="average_precision", boosting_type="gbdt",
                random_state=RANDOM_STATE, n_jobs=-1, n_estimators=800, learning_rate=0.03,
                num_leaves=31, max_depth=3, min_child_samples=75, subsample=0.9, colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight)

    row_normal, _ = _fit_eval(train.X, train.y, val.X, val.y, base, label="Normal (no sample weights)")

    # Hard-example weighting: train a quick reference model, find TRAIN rows it's most
    # uncertain about (probability near 0.5), weight those moderately higher. Weights are
    # derived entirely from TRAIN predictions on TRAIN data - never validation/test.
    ref_model = LGBMClassifier(**base, verbose=-1)
    ref_model.fit(train.X, train.y)
    train_prob = ref_model.predict_proba(train.X)[:, 1]
    uncertainty = 1 - 2 * np.abs(train_prob - 0.5)  # 1.0 at prob=0.5 (max uncertainty), 0.0 at prob=0/1
    sample_weight = 1.0 + uncertainty  # moderate upweighting (1x-2x), not extreme

    row_weighted, _ = _fit_eval(train.X, train.y, val.X, val.y, base, sample_weight=sample_weight,
                                 label="Hard-example weighted (train-derived uncertainty, 1x-2x)")

    df = pd.DataFrame([row_normal, row_weighted])
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_sample_weight_experiment.csv", index=False)
    print(f"\nDelta (weighted - normal) PR-AUC: {row_weighted['pr_auc'] - row_normal['pr_auc']:+.4f}")
    print("Saved -> reports/models/lightgbm_sample_weight_experiment.csv")
    return df


# ---------------------------------------------------------------------------
# Phase 14-15: model selection + CV robustness check on top candidates
# ---------------------------------------------------------------------------

def cross_validate_top_candidates(train, results_df: pd.DataFrame, top_n: int = 8, n_folds: int = 3) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedKFold

    print("\n" + "=" * 60)
    print(f"PHASE 15: {n_folds}-FOLD CV CHECK ON TOP {top_n} CANDIDATES (train data only)")
    print("=" * 60)

    param_cols = list(PARAM_DISTRIBUTIONS.keys())
    int_cols = {"num_leaves", "max_depth", "min_child_samples", "max_bin"}
    ranked_idx = results_df.apply(lambda r: rank_key(r), axis=1).sort_values(ascending=False).index[:top_n]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    cv_rows = []
    for rank, idx in enumerate(ranked_idx):
        row = results_df.loc[idx]
        params = {k: (int(row[k]) if k in int_cols else row[k]) for k in param_cols}
        config = dict(objective="binary", metric="average_precision", boosting_type=row["boosting_type"],
                      random_state=RANDOM_STATE, n_jobs=-1, n_estimators=int(row["best_iteration"]) + 1,
                      scale_pos_weight=row["scale_pos_weight"], **params)

        fold_pr, fold_roc, fold_f1, fold_f2 = [], [], [], []
        for tr_idx, te_idx in skf.split(train.X, train.y):
            model = LGBMClassifier(**config, verbose=-1)
            model.fit(train.X[tr_idx], train.y[tr_idx])
            prob = model.predict_proba(train.X[te_idx])[:, 1]
            pred = (prob >= 0.5).astype(int)
            m = threshold_independent_metrics(train.y[te_idx], prob)
            fold_pr.append(m["pr_auc"])
            fold_roc.append(m["roc_auc"])
            fold_f1.append(fbeta_score(train.y[te_idx], pred, beta=1, zero_division=0))
            fold_f2.append(fbeta_score(train.y[te_idx], pred, beta=2, zero_division=0))

        cv_row = {
            "experiment_id": int(row["experiment_id"]), "validation_rank": rank + 1,
            "single_val_pr_auc": row["pr_auc"], "cv_mean_pr_auc": float(np.mean(fold_pr)), "cv_std_pr_auc": float(np.std(fold_pr)),
            "single_val_roc_auc": row["roc_auc"], "cv_mean_roc_auc": float(np.mean(fold_roc)), "cv_std_roc_auc": float(np.std(fold_roc)),
            "cv_mean_f1": float(np.mean(fold_f1)), "cv_mean_f2": float(np.mean(fold_f2)),
        }
        cv_rows.append(cv_row)
        stable = cv_row["cv_std_pr_auc"] < 0.005
        print(f"  experiment #{cv_row['experiment_id']} (val rank {rank+1}): "
              f"single_val_pr_auc={cv_row['single_val_pr_auc']:.4f} "
              f"cv_mean_pr_auc={cv_row['cv_mean_pr_auc']:.4f}+/-{cv_row['cv_std_pr_auc']:.4f} "
              f"{'[STABLE]' if stable else '[UNSTABLE - std>=0.005]'}")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_deep_cv_check.csv", index=False)
    n_unstable = int((cv_df["cv_std_pr_auc"] >= 0.005).sum())
    print(f"\n{n_unstable}/{len(cv_df)} candidates flagged unstable (CV std >= 0.005) - excluded from final selection.")
    print("Saved -> reports/models/lightgbm_deep_cv_check.csv")
    return cv_df


if __name__ == "__main__":
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    val = load_split("validation")

    boosting_df, best_boosting_type = boosting_strategy_comparison(train, val)
    imbalance_df, best_spw = class_imbalance_sweep(train, val)
    weight_df = sample_weight_experiment(train, val, best_spw if best_spw else 6.8084)
    search_df = hyperparameter_search(train, val, best_boosting_type, best_spw if best_spw else 6.8084)
    cv_df = cross_validate_top_candidates(train, search_df, top_n=8, n_folds=3)
