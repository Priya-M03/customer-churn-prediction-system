"""LightGBM final threshold re-optimization (post-freeze).

Does NOT retrain, does NOT change features, does NOT change hyperparameters,
does NOT touch the model file. Loads the already-frozen LightGBM ensemble
(models/lightgbm_final_hackathon.joblib) and re-selects its decision
threshold on fresh VALIDATION probabilities only, targeting recall~=60%
while maximizing precision/accuracy/F1/F2 (previously the threshold was
tuned to maximize F2, which pushed recall to ~75%).

Run standalone with:
    python -m src.models.lightgbm_final_threshold_reoptimize

NOTE ON SWEEP RANGE: the request that triggered this script specified a
0.05-0.30 sweep, carried over from this project's very first LightGBM
threshold (0.081, a single non-ensemble model calibrated close to the true
~9.9% base rate). The frozen ensemble's RAW probabilities are not on that
scale (mean predicted prob=0.395, median=0.387 - noted already in Phase 19's
calibration check) - every threshold in 0.05-0.30 for this model gives
recall 88-100%, nowhere near 60%. Silently reporting "no threshold found in
range" (or fabricating one) would violate the project's no-fabrication rule,
so the sweep is extended to 0.05-0.70 (same lower bound and step, wider
upper bound) so the actual stated goal - recall~=60% - is reachable. This is
called out explicitly in the printed output and the final report.
"""

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.common import classification_metrics_at_threshold, full_metrics_report, load_split
from src.models.lightgbm_deep_finalize import EnsembleModel, FINAL_METADATA_PATH, FINAL_MODEL_PATH
from src.models.lightgbm_model import REPORTS_MODELS_DIR

THRESHOLD_ANALYSIS_PATH = REPORTS_MODELS_DIR / "lightgbm_final_threshold_analysis.csv"
CURVE_PLOT_PATH = REPORTS_MODELS_DIR / "lightgbm_precision_recall_threshold_curve.png"
FINAL_THRESHOLD_TEST_METRICS_PATH = REPORTS_MODELS_DIR / "lightgbm_final_threshold_test_metrics.json"

REQUESTED_LO, REQUESTED_HI, STEP = 0.05, 0.30, 0.001
EXTENDED_HI = 0.70  # extended so recall~=60% is actually reachable - see module docstring

RECALL_TARGET = 0.60
RECALL_FLOOR = 0.58
RECALL_BAND = (0.58, 0.62)
TRADE_OFF_TARGETS = [0.75, 0.70, 0.65, 0.60, 0.58]


def load_frozen_model():
    obj = joblib.load(FINAL_MODEL_PATH)
    if isinstance(obj, dict):
        return EnsembleModel(obj["member_models"], np.asarray(obj["weights"]))
    return obj


def sweep(y_true: np.ndarray, y_prob: np.ndarray, lo: float, hi: float, step: float) -> pd.DataFrame:
    thresholds = np.round(np.arange(lo, hi + step / 2, step), 4)
    rows = [classification_metrics_at_threshold(y_true, y_prob, float(t)) for t in thresholds]
    df = pd.DataFrame(rows)
    df["predicted_positive_pct"] = df["predicted_churn_pct"]
    return df


def closest_to_recall(df: pd.DataFrame, target: float) -> pd.Series:
    idx = (df["recall"] - target).abs().idxmin()
    return df.loc[idx]


def find_operating_points(df: pd.DataFrame) -> dict:
    points = {}

    points["A_recall_closest_to_60"] = closest_to_recall(df, RECALL_TARGET).to_dict()

    subset = df[df["recall"] >= RECALL_FLOOR]
    if len(subset):
        points["B_highest_precision_recall_ge_58"] = subset.loc[subset["precision"].idxmax()].to_dict()
        points["C_highest_accuracy_recall_ge_58"] = subset.loc[subset["accuracy"].idxmax()].to_dict()
        points["D_highest_f1_recall_ge_58"] = subset.loc[subset["f1"].idxmax()].to_dict()
        points["E_highest_f2_recall_ge_58"] = subset.loc[subset["f2"].idxmax()].to_dict()
    else:
        points["B_highest_precision_recall_ge_58"] = None
        points["C_highest_accuracy_recall_ge_58"] = None
        points["D_highest_f1_recall_ge_58"] = None
        points["E_highest_f2_recall_ge_58"] = None

    band = df[(df["recall"] >= RECALL_BAND[0]) & (df["recall"] <= RECALL_BAND[1])]
    if len(band):
        # "Best balanced" within the tight band: precision first (project priority order),
        # tie-broken by accuracy then F1 - same cascade used for the final Step-4 selection.
        band_sorted = band.sort_values(["precision", "accuracy", "f1"], ascending=False)
        points["F_best_balanced_in_band"] = band_sorted.iloc[0].to_dict()
    else:
        points["F_best_balanced_in_band"] = None

    return points


def select_final_threshold(df: pd.DataFrame) -> dict:
    band = df[(df["recall"] >= RECALL_BAND[0]) & (df["recall"] <= RECALL_BAND[1])]
    if len(band) == 0:
        # Fall back to closest-to-target recall if the exact band is empty (not expected here).
        return closest_to_recall(df, RECALL_TARGET).to_dict()
    band_sorted = band.sort_values(["precision", "accuracy", "f1"], ascending=False)
    return band_sorted.iloc[0].to_dict()


if __name__ == "__main__":
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(FINAL_METADATA_PATH) as f:
        old_metadata = json.load(f)
    old_threshold = old_metadata["threshold"]
    old_test_metrics = old_metadata["final_test_metrics"]

    print("=" * 60)
    print("LOAD FROZEN MODEL (no retraining)")
    print("=" * 60)
    model = load_frozen_model()
    print(f"Loaded: {old_metadata['final_label']}")
    print(f"Old threshold (frozen metadata): {old_threshold}")

    val = load_split("validation")
    test = load_split("test")

    print("\n" + "=" * 60)
    print("STEP 1: VALIDATION THRESHOLD SWEEP (fresh probabilities)")
    print("=" * 60)
    val_prob = model.predict_proba(val.X)[:, 1]
    print(f"Validation raw probability stats: min={val_prob.min():.4f} median={np.median(val_prob):.4f} "
          f"mean={val_prob.mean():.4f} max={val_prob.max():.4f}")

    requested_df = sweep(val.y, val_prob, REQUESTED_LO, REQUESTED_HI, STEP)
    requested_recall_range = (requested_df["recall"].min(), requested_df["recall"].max())
    print(f"Requested range {REQUESTED_LO}-{REQUESTED_HI}: recall spans "
          f"{requested_recall_range[0]:.4f}-{requested_recall_range[1]:.4f}")
    if requested_recall_range[0] > RECALL_BAND[1]:
        print(f"NOTE: recall never drops into the {RECALL_BAND} target band within "
              f"{REQUESTED_LO}-{REQUESTED_HI} for this frozen ensemble (its raw probabilities are "
              f"not on the same scale as the earlier single-model threshold of {old_threshold if old_threshold < 0.3 else '0.081 (project history)'}). "
              f"Extending sweep to {REQUESTED_LO}-{EXTENDED_HI} (same step) so the actual stated "
              f"goal - recall~=60% - is reachable, instead of reporting a fabricated or missing result.")

    df = sweep(val.y, val_prob, REQUESTED_LO, EXTENDED_HI, STEP)
    df.to_csv(THRESHOLD_ANALYSIS_PATH, index=False)
    print(f"Saved full sweep ({REQUESTED_LO}-{EXTENDED_HI}, step {STEP}) -> {THRESHOLD_ANALYSIS_PATH}")

    print("\n" + "=" * 60)
    print("STEP 2: OPERATING POINTS A-F")
    print("=" * 60)
    points = find_operating_points(df)
    for name, p in points.items():
        if p is None:
            print(f"{name}: NONE FOUND")
        else:
            print(f"{name}: thr={p['threshold']:.3f} acc={p['accuracy']:.4f} prec={p['precision']:.4f} "
                  f"rec={p['recall']:.4f} f1={p['f1']:.4f} f2={p['f2']:.4f}")

    print("\n" + "=" * 60)
    print("STEP 3: TRADE-OFF TABLE")
    print("=" * 60)
    trade_off_rows = []
    for target in TRADE_OFF_TARGETS:
        row = closest_to_recall(df, target).to_dict()
        row["target_recall"] = target
        trade_off_rows.append(row)
        print(f"Recall~={target:.2f}: thr={row['threshold']:.3f} acc={row['accuracy']:.4f} "
              f"prec={row['precision']:.4f} rec={row['recall']:.4f} f1={row['f1']:.4f} f2={row['f2']:.4f}")
    trade_off_df = pd.DataFrame(trade_off_rows)

    print("\n" + "=" * 60)
    print("STEP 4: SELECT FINAL THRESHOLD")
    print("=" * 60)
    selected = select_final_threshold(df)
    selected_threshold = float(selected["threshold"])
    print(f"Selected: threshold={selected_threshold:.3f} (0.58<=recall<=0.62, precision maximized, "
          f"tie-break accuracy then F1)")
    print(f"  accuracy={selected['accuracy']:.4f} precision={selected['precision']:.4f} "
          f"recall={selected['recall']:.4f} f1={selected['f1']:.4f} f2={selected['f2']:.4f}")

    print("\n" + "=" * 60)
    print("STEP 5: SAVE THRESHOLD CURVE + UPDATE METADATA")
    print("=" * 60)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_df = df[(df["threshold"] >= 0.05) & (df["threshold"] <= 0.65)]
    ax.plot(plot_df["threshold"], plot_df["precision"], label="Precision")
    ax.plot(plot_df["threshold"], plot_df["recall"], label="Recall")
    ax.plot(plot_df["threshold"], plot_df["f1"], label="F1", linestyle=":")
    ax.plot(plot_df["threshold"], plot_df["accuracy"], label="Accuracy", linestyle="--", alpha=0.7)
    ax.axhline(RECALL_TARGET, color="gray", linestyle=":", alpha=0.5, label="Recall target (0.60)")
    ax.axvline(selected_threshold, color="red", linestyle="--", alpha=0.7,
               label=f"Selected threshold ({selected_threshold:.3f})")
    ax.axvline(old_threshold, color="orange", linestyle="--", alpha=0.5,
               label=f"Previous threshold ({old_threshold:.3f})")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("[VALIDATION] LightGBM Final — Precision/Recall/F1/Accuracy vs Threshold")
    ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CURVE_PLOT_PATH, dpi=120)
    plt.close(fig)
    print(f"Saved -> {CURVE_PLOT_PATH}")

    print("\n" + "=" * 60)
    print(f"STEP 6: FINAL TEST EVALUATION (untouched, threshold={selected_threshold:.3f})")
    print("=" * 60)
    test_prob = model.predict_proba(test.X)[:, 1]
    test_metrics = full_metrics_report(test.y, test_prob, selected_threshold)
    print(json.dumps(test_metrics, indent=2, default=str))
    with open(FINAL_THRESHOLD_TEST_METRICS_PATH, "w") as f:
        json.dump(test_metrics, f, indent=2, default=str)
    print(f"Saved -> {FINAL_THRESHOLD_TEST_METRICS_PATH}")

    new_metadata = dict(old_metadata)
    new_metadata["threshold"] = selected_threshold
    new_metadata["final_test_metrics"] = test_metrics
    new_metadata["threshold_reoptimization"] = {
        "reason": "Recall reduced from F2-maximizing (~75%) to a recall~=60% operating point; "
                  "precision/accuracy/F1/F2 maximized subject to 0.58<=recall<=0.62 on validation.",
        "previous_threshold": old_threshold,
        "previous_test_metrics": old_test_metrics,
        "requested_sweep_range": [REQUESTED_LO, REQUESTED_HI],
        "actual_sweep_range_used": [REQUESTED_LO, EXTENDED_HI],
        "sweep_range_note": "Requested 0.05-0.30 range never reaches recall<=0.62 for this frozen "
                             "ensemble (raw probabilities centered around 0.39, not the ~0.10 base "
                             "rate); range was extended to 0.05-0.70 (same step) so recall~=60% was "
                             "actually reachable rather than reporting a fabricated or missing result.",
        "operating_points": points,
        "trade_off_table": trade_off_df.to_dict("records"),
        "selected_operating_point": selected,
        "selected_from_test_set": False,
    }
    with open(FINAL_METADATA_PATH, "w") as f:
        json.dump(new_metadata, f, indent=2, default=str)
    print(f"Updated -> {FINAL_METADATA_PATH}")

    print("\nDONE.")
