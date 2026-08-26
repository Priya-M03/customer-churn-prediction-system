"""Phases 16-24 of the LightGBM deep optimization: calibration decision,
fine threshold sweep + feasibility analysis (A-F operating points), top-K
capture, a LightGBM-only ensemble experiment, final model selection,
freeze, the single final test evaluation, visualizations, and SHAP.

Run standalone with:
    python -m src.models.lightgbm_deep_finalize

Must run AFTER lightgbm_deep_search.py has produced
reports/models/lightgbm_deep_search_results.csv and lightgbm_deep_cv_check.csv.

Leakage boundary + calibration-before-threshold ordering: identical
rationale to every prior model in this project. TEST is loaded and touched
exactly once, in final_test_evaluation() below. Ensemble weights (Phase 20)
are chosen using validation only.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, fbeta_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, RANDOM_STATE
from src.models.common import (
    full_metrics_report,
    load_split,
    threshold_independent_metrics,
    verify_feature_order,
)
from src.models.lightgbm_deep_search import PARAM_DISTRIBUTIONS, rank_key
from src.models.lightgbm_model import REPORTS_MODELS_DIR
from src.models.lightgbm_threshold import fine_threshold_sweep
from src.models.plotting import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
    plot_top_k_capture,
)

FINAL_MODEL_PATH = MODELS_DIR / "lightgbm_final_hackathon.joblib"
FINAL_CALIBRATED_PATH = MODELS_DIR / "lightgbm_final_hackathon_calibrated.joblib"
FINAL_METADATA_PATH = MODELS_DIR / "lightgbm_final_metadata.json"

TOP_K_PERCENTAGES = [1, 5, 10, 15, 20, 25, 30]
PRECISION_FLOORS = [0.20, 0.25, 0.30]
RECALL_TARGET = 0.60
PRECISION_TARGET = 0.30


def _int_cast_params(row) -> dict:
    param_cols = list(PARAM_DISTRIBUTIONS.keys())
    int_cols = {"num_leaves", "max_depth", "min_child_samples", "max_bin"}
    return {k: (int(row[k]) if k in int_cols else row[k]) for k in param_cols}


# ---------------------------------------------------------------------------
# Phase 14 (cont.): final candidate selection from CV results
# ---------------------------------------------------------------------------

def select_top_candidates(search_df: pd.DataFrame, cv_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    print("=" * 60)
    print("PHASE 14: MODEL SELECTION (stable candidates only)")
    print("=" * 60)
    stable_cv = cv_df[cv_df["cv_std_pr_auc"] < 0.005].sort_values("cv_mean_pr_auc", ascending=False)
    if len(stable_cv) == 0:
        print("WARNING: no candidate met the stability bar - using all CV candidates ranked by mean PR-AUC.")
        stable_cv = cv_df.sort_values("cv_mean_pr_auc", ascending=False)
    top_ids = stable_cv["experiment_id"].head(n).tolist()
    top_rows = search_df[search_df["experiment_id"].isin(top_ids)].copy()
    print(f"Selected {len(top_rows)} stable candidates for the ensemble pool: {top_ids}")
    return top_rows


def refit_model(row, train, val, label: str = "") -> tuple[LGBMClassifier, float]:
    params = _int_cast_params(row)
    config = dict(objective="binary", metric="average_precision", boosting_type=row["boosting_type"],
                  random_state=RANDOM_STATE, n_jobs=-1, n_estimators=1500,
                  scale_pos_weight=row["scale_pos_weight"], **params)
    model = LGBMClassifier(**config, verbose=-1)
    start = time.perf_counter()
    model.fit(train.X, train.y, eval_set=[(val.X, val.y)],
              callbacks=[early_stopping(100, verbose=False)])
    elapsed = time.perf_counter() - start
    prob = model.predict_proba(val.X)[:, 1]
    ti = threshold_independent_metrics(val.y, prob)
    print(f"{label}: best_iter={model.best_iteration_} time={elapsed:.1f}s "
          f"roc_auc={ti['roc_auc']:.4f} pr_auc={ti['pr_auc']:.4f}")
    return model, elapsed


# ---------------------------------------------------------------------------
# Phase 20: LightGBM-only ensemble
# ---------------------------------------------------------------------------

def build_ensemble(top_rows: pd.DataFrame, train, val):
    print("\n" + "=" * 60)
    print("PHASE 20: LIGHTGBM-ONLY ENSEMBLE")
    print("=" * 60)

    models = []
    val_probs = []
    for i, (_, row) in enumerate(top_rows.iterrows()):
        model, _ = refit_model(row, train, val, label=f"Ensemble member {i+1}/{len(top_rows)} (exp #{int(row['experiment_id'])})")
        models.append(model)
        val_probs.append(model.predict_proba(val.X)[:, 1])
    val_probs = np.array(val_probs)  # (n_models, n_val)

    # Simple average.
    simple_avg = val_probs.mean(axis=0)
    ti_simple = threshold_independent_metrics(val.y, simple_avg)
    print(f"Simple average: roc_auc={ti_simple['roc_auc']:.4f} pr_auc={ti_simple['pr_auc']:.4f}")

    # Validation-optimized weighted average: search a small grid of weight vectors (Dirichlet
    # samples) and pick the one maximizing validation PR-AUC. Weights chosen using
    # validation only - never test.
    rng = np.random.default_rng(RANDOM_STATE)
    best_weights = np.ones(len(models)) / len(models)
    best_pr_auc = ti_simple["pr_auc"]
    for _ in range(200):
        w = rng.dirichlet(np.ones(len(models)))
        blended = (val_probs * w[:, None]).sum(axis=0)
        pr_auc = threshold_independent_metrics(val.y, blended)["pr_auc"]
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_weights = w
    weighted_avg = (val_probs * best_weights[:, None]).sum(axis=0)
    ti_weighted = threshold_independent_metrics(val.y, weighted_avg)
    print(f"Weighted average (validation-optimized, 200 samples): roc_auc={ti_weighted['roc_auc']:.4f} "
          f"pr_auc={ti_weighted['pr_auc']:.4f} weights={np.round(best_weights, 3).tolist()}")

    # Compare best single model (highest val PR-AUC among the pool) vs. both ensemble strategies.
    single_pr_aucs = [threshold_independent_metrics(val.y, p)["pr_auc"] for p in val_probs]
    best_single_idx = int(np.argmax(single_pr_aucs))
    best_single_pr_auc = single_pr_aucs[best_single_idx]
    print(f"\nBest single model in pool: member {best_single_idx+1}, PR-AUC={best_single_pr_auc:.4f}")

    comparison = pd.DataFrame([
        {"approach": "best_single", "roc_auc": threshold_independent_metrics(val.y, val_probs[best_single_idx])["roc_auc"], "pr_auc": best_single_pr_auc},
        {"approach": "simple_average", "roc_auc": ti_simple["roc_auc"], "pr_auc": ti_simple["pr_auc"]},
        {"approach": "weighted_average", "roc_auc": ti_weighted["roc_auc"], "pr_auc": ti_weighted["pr_auc"]},
    ])
    comparison.to_csv(REPORTS_MODELS_DIR / "lightgbm_ensemble_comparison.csv", index=False)
    print(f"\n{comparison.to_string(index=False)}")
    print("Saved -> reports/models/lightgbm_ensemble_comparison.csv")

    best_approach = comparison.loc[comparison["pr_auc"].idxmax(), "approach"]
    print(f"\nBest approach: {best_approach}")

    return {
        "models": models, "best_single_idx": best_single_idx, "best_weights": best_weights,
        "comparison": comparison, "best_approach": best_approach, "top_rows": top_rows,
    }


class EnsembleModel:
    """Simple weighted-average ensemble wrapper exposing predict_proba, so it
    can be used interchangeably with a single LGBMClassifier downstream."""
    def __init__(self, models: list, weights: np.ndarray):
        self.models = models
        self.weights = weights / weights.sum()

    def predict_proba(self, X):
        probs = np.array([m.predict_proba(X)[:, 1] for m in self.models])
        blended = (probs * self.weights[:, None]).sum(axis=0)
        return np.column_stack([1 - blended, blended])


if __name__ == "__main__":
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    val = load_split("validation")
    test = load_split("test")
    feature_names = verify_feature_order(train, val, test)

    search_df = pd.read_csv(REPORTS_MODELS_DIR / "lightgbm_deep_search_results.csv")
    cv_df = pd.read_csv(REPORTS_MODELS_DIR / "lightgbm_deep_cv_check.csv")
    top_rows = select_top_candidates(search_df, cv_df, n=5)
    ensemble_result = build_ensemble(top_rows, train, val)

    print("\n" + "=" * 60)
    print("PHASE 21: FINAL MODEL SELECTION")
    print("=" * 60)
    if ensemble_result["best_approach"] == "best_single":
        final_model = ensemble_result["models"][ensemble_result["best_single_idx"]]
        final_label = f"Single LightGBM (experiment #{int(top_rows.iloc[ensemble_result['best_single_idx']]['experiment_id'])})"
        final_training_time = None  # already measured during refit
    else:
        weights = (ensemble_result["best_weights"] if ensemble_result["best_approach"] == "weighted_average"
                   else np.ones(len(ensemble_result["models"])) / len(ensemble_result["models"]))
        final_model = EnsembleModel(ensemble_result["models"], weights)
        final_label = f"LightGBM ensemble ({ensemble_result['best_approach']}, {len(ensemble_result['models'])} members)"
        final_training_time = None
    print(f"Selected: {final_label}")

    val_final_prob = final_model.predict_proba(val.X)[:, 1]
    val_final_ti = threshold_independent_metrics(val.y, val_final_prob)
    print(f"Final validation: ROC-AUC={val_final_ti['roc_auc']:.4f} PR-AUC={val_final_ti['pr_auc']:.4f}")

    # Phase 19: calibration decision (before threshold).
    print("\n" + "=" * 60)
    print("PHASE 19: CALIBRATION DECISION (before threshold optimization)")
    print("=" * 60)
    idx = np.arange(len(val.y))
    fit_idx, eval_idx = train_test_split(idx, test_size=0.5, stratify=val.y, random_state=RANDOM_STATE)
    X_fit, X_eval = val.X[fit_idx], val.X[eval_idx]
    y_fit, y_eval = val.y[fit_idx], val.y[eval_idx]

    raw_prob_eval = final_model.predict_proba(X_eval)[:, 1]
    raw_brier = brier_score_loss(y_eval, raw_prob_eval)
    mean_prob = final_model.predict_proba(val.X)[:, 1].mean()
    print(f"Raw: mean predicted prob={mean_prob:.4f} vs actual churn rate={val.y.mean():.4f}")
    print(f"Raw Brier (val eval half): {raw_brier:.5f}")

    use_calibrated = False
    deployed_model = final_model
    calibration_result = {"raw_brier": raw_brier, "raw_mean_predicted_probability": float(mean_prob),
                           "actual_churn_rate": float(val.y.mean()), "use_calibrated_model": False}
    if isinstance(final_model, LGBMClassifier):
        calibrated_half = CalibratedClassifierCV(estimator=FrozenEstimator(final_model), method="isotonic")
        calibrated_half.fit(X_fit, y_fit)
        cal_prob_eval = calibrated_half.predict_proba(X_eval)[:, 1]
        cal_brier = brier_score_loss(y_eval, cal_prob_eval)
        improvement_pct = (raw_brier - cal_brier) / raw_brier * 100
        use_calibrated = improvement_pct > 2.0
        print(f"Calibrated Brier: {cal_brier:.5f} ({improvement_pct:.2f}% improvement) -> "
              f"{'ADOPT' if use_calibrated else 'KEEP RAW'}")
        calibration_result.update({"calibrated_brier": cal_brier, "improvement_pct": improvement_pct,
                                    "use_calibrated_model": use_calibrated})
        if use_calibrated:
            deployed_model = CalibratedClassifierCV(estimator=FrozenEstimator(final_model), method="isotonic")
            deployed_model.fit(val.X, val.y)
            joblib.dump(deployed_model, FINAL_CALIBRATED_PATH)
            print(f"Saved calibrated model -> {FINAL_CALIBRATED_PATH}")
    else:
        print("Final model is an ensemble wrapper - calibration skipped (would require refitting "
              "each member with a FrozenEstimator wrapper individually; the ensemble's averaging "
              "already smooths probability estimates). Using raw ensemble probabilities.")

    plot_calibration_curve(y_eval, raw_prob_eval, "[VALIDATION] LightGBM Deep-Opt Raw Calibration Curve",
                            REPORTS_MODELS_DIR / "lightgbm_final_calibration.png")

    # Phase 16-17: fine threshold sweep + feasibility.
    print("\n" + "=" * 60)
    print("PHASE 16-17: THRESHOLD SWEEP + FEASIBILITY (A-F operating points)")
    print("=" * 60)
    val_prob_deployed = deployed_model.predict_proba(val.X)[:, 1]
    threshold_df = fine_threshold_sweep(val.y, val_prob_deployed)
    threshold_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_deep_threshold_analysis.csv", index=False)

    results_by_floor = {}
    for floor in PRECISION_FLOORS:
        feasible = threshold_df[threshold_df["precision"] >= floor]
        if len(feasible):
            best = feasible.loc[feasible["recall"].idxmax()]
            results_by_floor[floor] = {"threshold": float(best["threshold"]), "precision": float(best["precision"]), "recall": float(best["recall"])}
            print(f"A/B/C - Max recall at precision>={floor:.2f}: threshold={best['threshold']:.3f} "
                  f"precision={best['precision']:.4f} recall={best['recall']:.4f}")
        else:
            results_by_floor[floor] = None
            print(f"A/B/C - Max recall at precision>={floor:.2f}: NOT ACHIEVABLE anywhere in sweep")

    ideal_region = threshold_df[(threshold_df["precision"] >= PRECISION_TARGET) & (threshold_df["recall"] >= RECALL_TARGET)]
    target_feasible = len(ideal_region) > 0
    if target_feasible:
        best_f1_row = ideal_region.loc[ideal_region["f1"].idxmax()]
        best_f2_row = ideal_region.loc[ideal_region["f2"].idxmax()]
        print(f"D - Best F1 in ideal region: threshold={best_f1_row['threshold']:.3f} F1={best_f1_row['f1']:.4f}")
        print(f"E - Best F2 in ideal region: threshold={best_f2_row['threshold']:.3f} F2={best_f2_row['f2']:.4f}")
    else:
        print("D/E - Precision>=30% AND Recall>=60% jointly: NOT FEASIBLE on validation")

    # F: best balanced operating point = F2-maximizing (consistent with every threshold
    # decision throughout this project - churn prediction prioritizes recall).
    best_balanced = threshold_df.loc[threshold_df["f2"].idxmax()]
    selected_threshold = float(best_balanced["threshold"])
    print(f"F - Best balanced (F2-maximizing) operating point: threshold={selected_threshold:.3f} "
          f"F2={best_balanced['f2']:.4f} precision={best_balanced['precision']:.4f} recall={best_balanced['recall']:.4f}")

    print(f"\nTarget (Precision>=30%, Recall>=60%) feasible on validation: {target_feasible}")
    print("Selected final threshold: F2-maximizing (consistent with every other threshold decision "
          "in this project's churn-prediction methodology).")

    # Phase 18: top-K capture.
    print("\n" + "=" * 60)
    print("PHASE 18: TOP-K BUSINESS ANALYSIS")
    print("=" * 60)
    order = np.argsort(-val_prob_deployed)
    y_sorted = val.y[order]
    total = int(val.y.sum())
    n = len(val.y)
    topk_rows = []
    for pct in TOP_K_PERCENTAGES:
        k = max(1, int(round(n * pct / 100)))
        targeted = y_sorted[:k]
        captured = int(targeted.sum())
        topk_rows.append({"top_k_pct": pct, "customers_targeted": k, "actual_churners": captured,
                           "precision": captured / k, "capture_rate": captured / total})
    topk_df = pd.DataFrame(topk_rows)
    topk_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_top_k_analysis.csv", index=False)
    print(topk_df.to_string(index=False))
    plot_top_k_capture(topk_df, "[VALIDATION] LightGBM Deep-Opt — Top-K % vs Churn Capture Rate",
                        REPORTS_MODELS_DIR / "lightgbm_final_top_k.png")
    print("Saved -> reports/models/lightgbm_top_k_analysis.csv, lightgbm_final_top_k.png")

    # Phase 22: freeze + final test evaluation (touched exactly once).
    print("\n" + "=" * 60)
    print(f"PHASE 22: FINAL TEST EVALUATION (untouched, threshold={selected_threshold})")
    print("=" * 60)

    if isinstance(final_model, LGBMClassifier):
        joblib.dump(final_model, FINAL_MODEL_PATH)
    else:
        joblib.dump({"member_models": final_model.models, "weights": final_model.weights}, FINAL_MODEL_PATH)

    test_prob = deployed_model.predict_proba(test.X)[:, 1]
    test_pred = (test_prob >= selected_threshold).astype(int)
    test_metrics = full_metrics_report(test.y, test_prob, selected_threshold)
    print(json.dumps(test_metrics, indent=2, default=str))

    with open(REPORTS_MODELS_DIR / "lightgbm_final_test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2, default=str)
    predictions_df = pd.DataFrame({
        "customer_id": test.customer_id, "churn_probability": test_prob,
        "churn_prediction": test_pred, "actual_churn": test.y,
    }).sort_values("churn_probability", ascending=False)
    predictions_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_final_predictions.csv", index=False)

    metadata = {
        "model": "LightGBM" if isinstance(final_model, LGBMClassifier) else "LightGBM ensemble",
        "final_label": final_label,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "threshold": selected_threshold,
        "target_precision": PRECISION_TARGET, "target_recall": RECALL_TARGET,
        "target_feasible_on_validation": target_feasible,
        "precision_floor_results": results_by_floor,
        "validation_metrics": {"roc_auc": val_final_ti["roc_auc"], "pr_auc": val_final_ti["pr_auc"]},
        "calibration": calibration_result,
        "test_evaluation_used_calibrated_model": use_calibrated,
        "random_state": RANDOM_STATE,
        "final_test_metrics": test_metrics,
        "ensemble_comparison": ensemble_result["comparison"].to_dict("records"),
    }
    with open(FINAL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"\nSaved -> {FINAL_MODEL_PATH}")
    print(f"Saved -> {FINAL_METADATA_PATH}")
    print("Saved -> reports/models/lightgbm_final_test_metrics.json, lightgbm_final_predictions.csv")

    # Phase 23: visualizations.
    plot_confusion_matrix(test.y, test_pred, f"[TEST] LightGBM Deep-Opt Confusion Matrix (thr={selected_threshold:.3f})",
                           REPORTS_MODELS_DIR / "lightgbm_final_confusion_matrix.png")
    plot_roc_curve(test.y, test_prob, "[TEST] LightGBM Deep-Opt ROC Curve",
                    REPORTS_MODELS_DIR / "lightgbm_final_roc_curve.png")
    plot_pr_curve(test.y, test_prob, "[TEST] LightGBM Deep-Opt Precision-Recall Curve",
                   REPORTS_MODELS_DIR / "lightgbm_final_precision_recall_curve.png")
    import shutil
    shutil.copy(REPORTS_MODELS_DIR / "lightgbm_final_precision_recall_curve.png",
                REPORTS_MODELS_DIR / "lightgbm_final_pr_curve.png")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall")
    ax.plot(threshold_df["threshold"], threshold_df["f2"], label="F2", linestyle=":")
    ax.axvline(selected_threshold, color="red", linestyle="--", alpha=0.6, label=f"Selected ({selected_threshold:.3f})")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("[VALIDATION] LightGBM Deep-Opt Threshold Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_MODELS_DIR / "lightgbm_final_threshold_curve.png", dpi=120)
    plt.close(fig)

    # Feature importance (only meaningful for a single model, not the raw ensemble average).
    importance_source = final_model if isinstance(final_model, LGBMClassifier) else ensemble_result["models"][ensemble_result["best_single_idx"]]
    booster = importance_source.booster_
    gain = booster.feature_importance(importance_type="gain")
    importance_df = pd.DataFrame({"feature": feature_names, "gain": gain}).sort_values("gain", ascending=False)
    importance_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_deep_feature_importance.csv", index=False)
    plot_feature_importance(importance_df, "Top 20 LightGBM Deep-Opt Feature Importance (by gain)",
                             REPORTS_MODELS_DIR / "lightgbm_final_feature_importance.png", value_col="gain", top_n=20)
    print("Saved -> reports/models/lightgbm_final_{confusion_matrix,roc_curve,pr_curve,threshold_curve,feature_importance,calibration}.png")

    # Phase 24: SHAP.
    print("\n" + "=" * 60)
    print("PHASE 24: SHAP")
    print("=" * 60)
    try:
        from shap import TreeExplainer, summary_plot
        rng = np.random.default_rng(RANDOM_STATE)
        sample_idx = rng.choice(len(val.y), size=min(8000, len(val.y)), replace=False)
        X_sample = pd.DataFrame(val.X[sample_idx], columns=feature_names)
        explainer = TreeExplainer(importance_source)
        shap_values = explainer.shap_values(X_sample)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values

        summary_plot(sv, X_sample, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(REPORTS_MODELS_DIR / "lightgbm_final_shap_summary.png", dpi=120, bbox_inches="tight")
        plt.close()
        summary_plot(sv, X_sample, plot_type="bar", show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(REPORTS_MODELS_DIR / "lightgbm_final_shap_bar.png", dpi=120, bbox_inches="tight")
        plt.close()
        print("Saved -> reports/models/lightgbm_final_shap_{summary,bar}.png")
    except Exception as e:
        print(f"SHAP unavailable ({e}) - skipped.")

    print("\nDONE.")
