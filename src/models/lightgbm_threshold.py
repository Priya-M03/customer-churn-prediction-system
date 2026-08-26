"""LightGBM threshold optimization and precision/recall feasibility analysis
(Phases 10-11).

Run standalone with:
    python -m src.models.lightgbm_threshold

Must run after the calibration decision (calibration changes the
probability scale, so the threshold must be tuned on whichever probabilities
are actually deployed - see lightgbm_evaluate.py for the calibration-first
ordering, consistent with every prior model in this project). This module
exposes reusable functions; lightgbm_evaluate.py calls them on the deployed
model's validation probabilities.

IMPORTANT: threshold tuning changes only threshold-DEPENDENT metrics
(precision, recall, F1, F2, accuracy, specificity). ROC-AUC and PR-AUC are
threshold-independent and are NOT recomputed per-threshold here - they stay
fixed at whatever the underlying probability ranking produces.
"""

import numpy as np
import pandas as pd

from src.models.common import classification_metrics_at_threshold

FINE_THRESHOLDS = np.round(np.arange(0.01, 0.501, 0.001), 3)


def fine_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    rows = [classification_metrics_at_threshold(y_true, y_prob, t) for t in FINE_THRESHOLDS]
    df = pd.DataFrame(rows)
    # Add specificity and predicted-positive-% explicitly (already in classification_metrics_at_threshold
    # as specificity/predicted_churn_pct, kept here under the Phase-10 requested names too).
    df["predicted_positive_pct"] = df["predicted_churn_pct"]
    return df


def precision_recall_feasibility(df: pd.DataFrame, precision_floor: float, recall_target: float) -> dict:
    """Phase 10-11: find the requested operating points and determine
    feasibility of precision_floor AND recall_target simultaneously."""
    result = {}

    # 1. Max recall with precision >= floor
    c1 = df[df["precision"] >= precision_floor]
    result["max_recall_at_precision_floor"] = (
        c1.loc[c1["recall"].idxmax()].to_dict() if len(c1) else None
    )

    # 2. Max precision with recall >= target
    c2 = df[df["recall"] >= recall_target]
    result["max_precision_at_recall_target"] = (
        c2.loc[c2["precision"].idxmax()].to_dict() if len(c2) else None
    )

    # 3 & 4. Best F1 / F2 where precision >= floor AND recall >= target (the ideal region)
    c34 = df[(df["precision"] >= precision_floor) & (df["recall"] >= recall_target)]
    result["best_f1_in_ideal_region"] = c34.loc[c34["f1"].idxmax()].to_dict() if len(c34) else None
    result["best_f2_in_ideal_region"] = c34.loc[c34["f2"].idxmax()].to_dict() if len(c34) else None

    # 5. Operating point closest to (precision_floor, recall_target) in euclidean distance
    dist = np.sqrt((df["precision"] - precision_floor) ** 2 + (df["recall"] - recall_target) ** 2)
    result["closest_to_target"] = df.loc[dist.idxmin()].to_dict()

    result["feasible"] = len(c34) > 0
    if result["feasible"]:
        result["max_recall_at_precision_floor_AND_recall_target"] = (
            c34.loc[c34["recall"].idxmax()].to_dict()
        )
    else:
        # Not feasible - report the two one-sided maxima already computed above,
        # which together describe the trade-off (Phase 11).
        result["max_recall_at_precision_floor_AND_recall_target"] = None

    return result


def print_feasibility_report(result: dict, precision_floor: float, recall_target: float) -> None:
    print(f"Feasibility check: Precision >= {precision_floor:.2f} AND Recall >= {recall_target:.2f}")
    print(f"  FEASIBLE: {result['feasible']}")
    print()
    r1 = result["max_recall_at_precision_floor"]
    print(f"1. Max recall at precision>={precision_floor:.2f}: " +
          (f"threshold={r1['threshold']:.3f} precision={r1['precision']:.4f} recall={r1['recall']:.4f}" if r1 else "NONE FOUND"))
    r2 = result["max_precision_at_recall_target"]
    print(f"2. Max precision at recall>={recall_target:.2f}: " +
          (f"threshold={r2['threshold']:.3f} precision={r2['precision']:.4f} recall={r2['recall']:.4f}" if r2 else "NONE FOUND"))
    r3 = result["best_f1_in_ideal_region"]
    print(f"3. Best F1 in ideal region: " +
          (f"threshold={r3['threshold']:.3f} F1={r3['f1']:.4f}" if r3 else "NONE - infeasible region"))
    r4 = result["best_f2_in_ideal_region"]
    print(f"4. Best F2 in ideal region: " +
          (f"threshold={r4['threshold']:.3f} F2={r4['f2']:.4f}" if r4 else "NONE - infeasible region"))
    r5 = result["closest_to_target"]
    print(f"5. Closest point to (precision={precision_floor:.2f}, recall={recall_target:.2f}): "
          f"threshold={r5['threshold']:.3f} precision={r5['precision']:.4f} recall={r5['recall']:.4f}")
