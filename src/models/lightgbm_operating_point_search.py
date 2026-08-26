"""LightGBM final operating-point optimization: fine threshold sweep on the
existing frozen model first (Steps 1-3); only if threshold alone cannot hit
Accuracy>=70% AND Recall>=55% AND Precision>=20% simultaneously, fall back to
a SMALL (10-15 config) validation-only LightGBM ranking-quality search
around the current best single-model configuration (Step 4), then a single
untouched test evaluation of whatever wins (Step 5).

Run standalone with:
    python -m src.models.lightgbm_operating_point_search

Does not touch test data until Step 5, and touches it exactly once there.
Step 4 configs vary only hyperparameters of a single LGBMClassifier around
experiment #39 from the prior deep search (reports/models/lightgbm_deep_search_results.csv)
- same 57 one-hot features, no feature engineering changes, no target/leakage changes.
"""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE
from src.models.common import (
    classification_metrics_at_threshold,
    full_metrics_report,
    load_split,
    threshold_independent_metrics,
    verify_feature_order,
)
from src.models.lightgbm_deep_finalize import EnsembleModel, FINAL_MODEL_PATH
from src.models.lightgbm_model import REPORTS_MODELS_DIR

FINE_SWEEP_PATH = REPORTS_MODELS_DIR / "lightgbm_operating_point_fine_sweep.csv"
STEP4_RESULTS_PATH = REPORTS_MODELS_DIR / "lightgbm_operating_point_step4_search.csv"
STEP4_TEST_METRICS_PATH = REPORTS_MODELS_DIR / "lightgbm_operating_point_final_test_metrics.json"

RECALL_MIN = 0.55
ACCURACY_MIN = 0.70
PRECISION_TARGET = 0.20

# Base config = experiment #39 from reports/models/lightgbm_deep_search_results.csv
# (best single-model candidate from the Phase 9 deep search: ROC-AUC=0.6908, PR-AUC=0.2120).
BASE_CONFIG = dict(
    num_leaves=127, max_depth=3, learning_rate=0.02, min_child_samples=100,
    subsample=0.9, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=0.1,
    min_split_gain=0.01, max_bin=127, scale_pos_weight=6.808416, boosting_type="goss",
)

# 13 diverse perturbations around BASE_CONFIG - not another wide random search,
# each changes 1-2 knobs at a time so the effect is attributable.
CANDIDATE_CONFIGS = [
    {"label": "base (exp #39)", **BASE_CONFIG},
    {"label": "num_leaves=63", **{**BASE_CONFIG, "num_leaves": 63}},
    {"label": "num_leaves=255", **{**BASE_CONFIG, "num_leaves": 255}},
    {"label": "max_depth=4", **{**BASE_CONFIG, "max_depth": 4}},
    {"label": "max_depth=5", **{**BASE_CONFIG, "max_depth": 5}},
    {"label": "learning_rate=0.01", **{**BASE_CONFIG, "learning_rate": 0.01}},
    {"label": "learning_rate=0.04", **{**BASE_CONFIG, "learning_rate": 0.04}},
    {"label": "min_child_samples=50", **{**BASE_CONFIG, "min_child_samples": 50}},
    {"label": "min_child_samples=200", **{**BASE_CONFIG, "min_child_samples": 200}},
    {"label": "more_regularization", **{**BASE_CONFIG, "reg_alpha": 2.0, "reg_lambda": 5.0}},
    {"label": "scale_pos_weight=0.5x", **{**BASE_CONFIG, "scale_pos_weight": 4.538944}},
    {"label": "scale_pos_weight=1.0x", **{**BASE_CONFIG, "scale_pos_weight": 9.077888}},
    {"label": "boosting_type=gbdt", **{**BASE_CONFIG, "boosting_type": "gbdt"}},
]

SEARCH_THRESHOLDS = np.round(np.arange(0.05, 0.9001, 0.001), 4)


def load_frozen_model():
    obj = joblib.load(FINAL_MODEL_PATH)
    if isinstance(obj, dict):
        return EnsembleModel(obj["member_models"], np.asarray(obj["weights"]))
    return obj


def fine_sweep(y_true, y_prob, lo, hi, step):
    thresholds = np.round(np.arange(lo, hi + step / 2, step), 4)
    rows = [classification_metrics_at_threshold(y_true, y_prob, float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def best_operating_point(df: pd.DataFrame) -> dict | None:
    """Point maximizing precision subject to accuracy>=ACCURACY_MIN and recall>=RECALL_MIN."""
    feasible = df[(df["accuracy"] >= ACCURACY_MIN) & (df["recall"] >= RECALL_MIN)]
    if len(feasible) == 0:
        return None
    return feasible.loc[feasible["precision"].idxmax()].to_dict()


def closest_fallback_point(df: pd.DataFrame) -> dict:
    """Used only for reporting when no threshold satisfies both constraints:
    highest accuracy among thresholds with recall>=RECALL_MIN (mirrors operating
    point A), so there's still something concrete to compare across configs."""
    subset = df[df["recall"] >= RECALL_MIN]
    if len(subset) == 0:
        subset = df
    return subset.loc[subset["accuracy"].idxmax()].to_dict()


if __name__ == "__main__":
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    val = load_split("validation")

    print("=" * 60)
    print("STEP 1: FINE THRESHOLD SWEEP ON EXISTING FROZEN MODEL (0.450-0.600, step 0.0001)")
    print("=" * 60)
    frozen_model = load_frozen_model()
    val_prob_frozen = frozen_model.predict_proba(val.X)[:, 1]
    fine_df = fine_sweep(val.y, val_prob_frozen, 0.450, 0.600, 0.0001)
    fine_df.to_csv(FINE_SWEEP_PATH, index=False)
    print(f"Saved {len(fine_df)} rows -> {FINE_SWEEP_PATH}")

    print("\n" + "=" * 60)
    print("STEP 2: OPERATING POINTS A-D")
    print("=" * 60)
    a_subset = fine_df[fine_df["recall"] >= RECALL_MIN]
    point_a = a_subset.loc[a_subset["accuracy"].idxmax()].to_dict() if len(a_subset) else None
    print("A. Highest accuracy where recall>=55%:", "NONE" if point_a is None else
          f"thr={point_a['threshold']:.4f} acc={point_a['accuracy']:.4f} prec={point_a['precision']:.4f} rec={point_a['recall']:.4f}")

    b_subset = fine_df[(fine_df["recall"] >= RECALL_MIN) & (fine_df["accuracy"] >= ACCURACY_MIN)]
    point_b = b_subset.loc[b_subset["precision"].idxmax()].to_dict() if len(b_subset) else None
    print("B. Highest precision where recall>=55% and accuracy>=70%:", "NONE" if point_b is None else
          f"thr={point_b['threshold']:.4f} acc={point_b['accuracy']:.4f} prec={point_b['precision']:.4f} rec={point_b['recall']:.4f}")

    # closeness to the (acc=70%, recall in 55-60%, precision=20%) target region
    recall_penalty = np.where((fine_df["recall"] >= 0.55) & (fine_df["recall"] <= 0.60), 0.0,
                               np.minimum(np.abs(fine_df["recall"] - 0.55), np.abs(fine_df["recall"] - 0.60)))
    dist = np.sqrt((fine_df["accuracy"] - 0.70) ** 2 + recall_penalty ** 2 + (fine_df["precision"] - 0.20) ** 2)
    point_c = fine_df.loc[dist.idxmin()].to_dict()
    print(f"C. Closest to (acc=70%, recall=55-60%, precision=20%): thr={point_c['threshold']:.4f} "
          f"acc={point_c['accuracy']:.4f} prec={point_c['precision']:.4f} rec={point_c['recall']:.4f}")

    d_subset = fine_df[(fine_df["accuracy"] >= ACCURACY_MIN) & (fine_df["recall"] >= RECALL_MIN)]
    point_d = d_subset.loc[d_subset["f1"].idxmax()].to_dict() if len(d_subset) else None
    print("D. Highest F1 where accuracy>=70% and recall>=55%:", "NONE" if point_d is None else
          f"thr={point_d['threshold']:.4f} f1={point_d['f1']:.4f}")

    print("\n" + "=" * 60)
    print("STEP 3: JOINT FEASIBILITY CHECK (threshold-only)")
    print("=" * 60)
    joint = fine_df[(fine_df["accuracy"] >= ACCURACY_MIN) & (fine_df["recall"] >= RECALL_MIN) &
                     (fine_df["precision"] >= PRECISION_TARGET)]
    threshold_only_achieved = len(joint) > 0
    if threshold_only_achieved:
        best_joint = joint.loc[joint["precision"].idxmax()].to_dict()
        print(f"ACHIEVED by threshold alone: thr={best_joint['threshold']:.4f} "
              f"acc={best_joint['accuracy']:.4f} prec={best_joint['precision']:.4f} rec={best_joint['recall']:.4f}")
    else:
        print("THRESHOLD-ONLY OPTIMIZATION CANNOT ACHIEVE THE TARGET.")
        best_joint = point_b  # closest feasible-on-(acc,recall) point found, precision short of 20%

    step4_results = None
    winner = None
    if not threshold_only_achieved:
        print("\n" + "=" * 60)
        print(f"STEP 4: SMALL VALIDATION-ONLY LIGHTGBM RANKING SEARCH ({len(CANDIDATE_CONFIGS)} configs)")
        print("=" * 60)
        train = load_split("train")
        verify_feature_order(train, val)

        rows = []
        fitted = {}
        for i, cfg in enumerate(CANDIDATE_CONFIGS, 1):
            label = cfg["label"]
            params = {k: v for k, v in cfg.items() if k != "label"}
            model = lgb.LGBMClassifier(
                objective="binary", n_estimators=1500, random_state=RANDOM_STATE, verbose=-1,
                metric="average_precision", **params,
            )
            model.fit(
                train.X, train.y, eval_set=[(val.X, val.y)],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            prob = model.predict_proba(val.X)[:, 1]
            ti = threshold_independent_metrics(val.y, prob)
            df = fine_sweep(val.y, prob, 0.05, 0.90, 0.001)
            point = best_operating_point(df)
            feasible = point is not None
            if not feasible:
                point = closest_fallback_point(df)
            row = {
                "config": label, "feasible_acc70_recall55": feasible,
                "threshold": point["threshold"], "accuracy": point["accuracy"],
                "precision": point["precision"], "recall": point["recall"],
                "f1": point["f1"], "f2": point["f2"],
                "roc_auc": ti["roc_auc"], "pr_auc": ti["pr_auc"],
                "best_iteration": model.best_iteration_,
            }
            rows.append(row)
            fitted[label] = model
            print(f"[{i}/{len(CANDIDATE_CONFIGS)}] {label}: feasible={feasible} "
                  f"thr={point['threshold']:.3f} acc={point['accuracy']:.4f} prec={point['precision']:.4f} "
                  f"rec={point['recall']:.4f} roc_auc={ti['roc_auc']:.4f} pr_auc={ti['pr_auc']:.4f}")

        step4_results = pd.DataFrame(rows)
        step4_results.to_csv(STEP4_RESULTS_PATH, index=False)
        print(f"\nSaved -> {STEP4_RESULTS_PATH}")

        ranked = step4_results.sort_values(
            by=["feasible_acc70_recall55", "precision", "recall", "f1", "f2", "pr_auc", "roc_auc"],
            ascending=[False, False, False, False, False, False, False],
        )
        winner_row = ranked.iloc[0]
        winner = {"config": winner_row["config"], "threshold": float(winner_row["threshold"]),
                  "model": fitted[winner_row["config"]], "row": winner_row.to_dict()}
        print(f"\nWinner: {winner['config']} @ threshold={winner['threshold']:.3f} "
              f"(feasible_acc70_recall55={winner_row['feasible_acc70_recall55']}, "
              f"precision={winner_row['precision']:.4f})")

    print("\n" + "=" * 60)
    print("STEP 5: FINAL TEST EVALUATION (untouched, exactly once)")
    print("=" * 60)
    test = load_split("test")
    if threshold_only_achieved:
        final_model = frozen_model
        final_threshold = float(best_joint["threshold"])
        final_label = "existing frozen LightGBM ensemble (threshold-only re-optimization)"
    else:
        final_model = winner["model"]
        final_threshold = winner["threshold"]
        final_label = f"new single LightGBM ({winner['config']})"

    test_prob = final_model.predict_proba(test.X)[:, 1]
    test_metrics = full_metrics_report(test.y, test_prob, final_threshold)
    print(f"Final model: {final_label}")
    print(f"Final threshold: {final_threshold}")
    print(json.dumps(test_metrics, indent=2, default=str))
    with open(STEP4_TEST_METRICS_PATH, "w") as f:
        json.dump({"final_label": final_label, "threshold": final_threshold,
                    "threshold_only_achieved_target": threshold_only_achieved,
                    "test_metrics": test_metrics}, f, indent=2, default=str)
    print(f"Saved -> {STEP4_TEST_METRICS_PATH}")

    print("\nDONE.")
