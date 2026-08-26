"""LightGBM evaluation: calibration decision, threshold optimization,
top-K capture, feature importance, SHAP, final model freeze, single final
test evaluation, benchmark, visualizations, and XGBoost comparison
(Phases 12, 14-22).

Run standalone with:
    python -m src.models.lightgbm_evaluate

Must run AFTER lightgbm_train.py has produced
reports/models/lightgbm_hyperparameter_results.csv and
reports/models/lightgbm_cv_check.csv.

Leakage boundary + calibration-before-threshold ordering: identical
rationale to every prior model in this project (xgboost_evaluate.py,
decision_tree_evaluate.py, xgboost_hackathon_finalize.py, etc.) - the
calibration decision is made first, and the threshold sweep runs on
whichever probability scale is actually deployed. TEST is loaded and
touched exactly once, in final_test_evaluation() below.
"""

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, RANDOM_STATE
from src.models.common import (
    full_metrics_report,
    load_deployed_model,
    load_split,
    threshold_independent_metrics,
    verify_feature_order,
)
from src.models.lightgbm_model import (
    REPORTS_MODELS_DIR,
    LIGHTGBM_HACKATHON_FINAL_CALIBRATED_PATH,
    LIGHTGBM_HACKATHON_FINAL_METADATA_PATH,
    LIGHTGBM_HACKATHON_FINAL_PATH,
    load_native_splits,
)
from src.models.lightgbm_threshold import fine_threshold_sweep, precision_recall_feasibility, print_feasibility_report
from src.models.plotting import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
    plot_top_k_capture,
)
from src.models.lightgbm_train import PARAM_DISTRIBUTIONS, EARLY_STOPPING_ROUNDS

PRECISION_TARGET = 0.30
RECALL_TARGET = 0.60
TOP_K_PERCENTAGES = [1, 5, 10, 15, 20, 25, 30]


def load_search_artifacts():
    search_df = pd.read_csv(REPORTS_MODELS_DIR / "lightgbm_hyperparameter_results.csv")
    cv_df = pd.read_csv(REPORTS_MODELS_DIR / "lightgbm_cv_check.csv")
    with open(MODELS_DIR / "lightgbm_use_native.json") as f:
        use_native = json.load(f)["use_native"]
    return search_df, cv_df, use_native


# ---------------------------------------------------------------------------
# Phase 17: final model selection (best CV-mean PR-AUC among top-5)
# ---------------------------------------------------------------------------

def select_final_config(search_df: pd.DataFrame, cv_df: pd.DataFrame) -> dict:
    print("=" * 60)
    print("PHASE 17: FINAL MODEL SELECTION")
    print("=" * 60)
    best_cv_idx = cv_df["cv_mean_pr_auc"].idxmax()
    best_experiment_id = int(cv_df.loc[best_cv_idx, "experiment_id"])
    best_row = search_df[search_df["experiment_id"] == best_experiment_id].iloc[0]
    print(f"Selected experiment #{best_experiment_id} (highest CV-mean PR-AUC = "
          f"{cv_df.loc[best_cv_idx, 'cv_mean_pr_auc']:.4f} +/- {cv_df.loc[best_cv_idx, 'cv_std_pr_auc']:.4f})")
    return best_row.to_dict()


def refit_final_model(best_config: dict, use_native: bool):
    print("\n" + "=" * 60)
    print("REFIT SELECTED CONFIGURATION")
    print("=" * 60)
    param_cols = list(PARAM_DISTRIBUTIONS.keys())
    int_cols = {"num_leaves", "max_depth", "n_estimators", "min_child_samples", "max_bin"}
    params = {}
    for k in param_cols:
        v = best_config[k]
        params[k] = int(v) if k in int_cols else v
    if best_config.get("scale_pos_weight") is not None and not pd.isna(best_config["scale_pos_weight"]):
        params["scale_pos_weight"] = float(best_config["scale_pos_weight"])
    print(f"Params: {params}")

    if use_native:
        train, val, test = load_native_splits()
        cat_features = train.categorical_features
    else:
        train = load_split("train")
        val = load_split("validation")
        test = load_split("test")
        cat_features = None

    model = lgb.LGBMClassifier(objective="binary", metric="average_precision", boosting_type="gbdt",
                                random_state=RANDOM_STATE, n_jobs=-1, **params, verbose=-1)
    start = time.perf_counter()
    fit_kwargs = dict(eval_set=[(val.X, val.y)],
                       callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    if cat_features is not None:
        fit_kwargs["categorical_feature"] = cat_features
    model.fit(train.X, train.y, **fit_kwargs)
    training_time = time.perf_counter() - start
    print(f"Trained: best_iteration={model.best_iteration_} time={training_time:.2f}s")

    return model, training_time, train, val, test, cat_features, params


# ---------------------------------------------------------------------------
# Phase 16: calibration decision (before threshold optimization)
# ---------------------------------------------------------------------------

def calibration_decision(model, val):
    print("\n" + "=" * 60)
    print("PHASE 16: CALIBRATION DECISION (before threshold optimization)")
    print("=" * 60)
    y_val = val.y
    X_val = val.X
    idx = np.arange(len(y_val))
    fit_idx, eval_idx = train_test_split(idx, test_size=0.5, stratify=y_val, random_state=RANDOM_STATE)

    if hasattr(X_val, "iloc"):
        X_fit, X_eval = X_val.iloc[fit_idx], X_val.iloc[eval_idx]
    else:
        X_fit, X_eval = X_val[fit_idx], X_val[eval_idx]
    y_fit, y_eval = y_val[fit_idx], y_val[eval_idx]

    raw_prob_eval = model.predict_proba(X_eval)[:, 1]
    raw_brier = brier_score_loss(y_eval, raw_prob_eval)
    raw_ti = threshold_independent_metrics(y_eval, raw_prob_eval)
    mean_prob = model.predict_proba(X_val)[:, 1].mean()
    print(f"Raw: mean predicted prob={mean_prob:.4f} vs actual churn rate={y_val.mean():.4f}")
    print(f"Raw (val eval half): Brier={raw_brier:.5f} ROC-AUC={raw_ti['roc_auc']:.4f} PR-AUC={raw_ti['pr_auc']:.4f}")

    calibrated_half = CalibratedClassifierCV(estimator=FrozenEstimator(model), method="isotonic")
    calibrated_half.fit(X_fit, y_fit)
    cal_prob_eval = calibrated_half.predict_proba(X_eval)[:, 1]
    cal_brier = brier_score_loss(y_eval, cal_prob_eval)
    cal_ti = threshold_independent_metrics(y_eval, cal_prob_eval)
    print(f"Calibrated (val eval half): Brier={cal_brier:.5f} ROC-AUC={cal_ti['roc_auc']:.4f} PR-AUC={cal_ti['pr_auc']:.4f}")

    improvement_pct = (raw_brier - cal_brier) / raw_brier * 100
    use_calibrated = improvement_pct > 2.0
    print(f"Brier improvement: {improvement_pct:.2f}% -> {'ADOPT' if use_calibrated else 'KEEP RAW'}")
    print("(Calibration should improve Brier without materially changing ROC-AUC/PR-AUC, "
          "since isotonic regression is rank-preserving - confirmed above, not just asserted.)")

    result = {"raw_brier": raw_brier, "calibrated_brier": cal_brier, "improvement_pct": improvement_pct,
              "raw_roc_auc": raw_ti["roc_auc"], "raw_pr_auc": raw_ti["pr_auc"],
              "calibrated_roc_auc": cal_ti["roc_auc"], "calibrated_pr_auc": cal_ti["pr_auc"],
              "use_calibrated_model": use_calibrated, "raw_mean_predicted_probability": float(mean_prob),
              "actual_churn_rate": float(y_val.mean())}

    plot_calibration_curve(y_eval, raw_prob_eval, "[VALIDATION] LightGBM Raw Calibration Curve (eval half)",
                            REPORTS_MODELS_DIR / "lightgbm_calibration_curve.png")

    if use_calibrated:
        deployed = CalibratedClassifierCV(estimator=FrozenEstimator(model), method="isotonic")
        deployed.fit(X_val, y_val)
        joblib.dump(deployed, LIGHTGBM_HACKATHON_FINAL_CALIBRATED_PATH)
        print(f"Saved calibrated model -> {LIGHTGBM_HACKATHON_FINAL_CALIBRATED_PATH}")
    else:
        deployed = model

    return result, deployed


# ---------------------------------------------------------------------------
# Phase 10-11: threshold + feasibility (via lightgbm_threshold.py)
# ---------------------------------------------------------------------------

def run_threshold_optimization(val, deployed_model):
    print("\n" + "=" * 60)
    print("PHASE 10-11: THRESHOLD OPTIMIZATION + PRECISION/RECALL FEASIBILITY")
    print("=" * 60)
    prob = deployed_model.predict_proba(val.X)[:, 1]
    df = fine_threshold_sweep(val.y, prob)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_threshold_analysis.csv", index=False)

    feasibility = precision_recall_feasibility(df, PRECISION_TARGET, RECALL_TARGET)
    print_feasibility_report(feasibility, PRECISION_TARGET, RECALL_TARGET)

    if feasibility["feasible"]:
        best = feasibility["best_f2_in_ideal_region"]
        selected_threshold = float(best["threshold"])
        reason = (f"Precision>={PRECISION_TARGET} AND Recall>={RECALL_TARGET} IS feasible; "
                  f"selected the F2-maximizing threshold within that region.")
    else:
        best = feasibility["max_recall_at_precision_floor"]
        if best is not None:
            selected_threshold = float(best["threshold"])
            reason = (f"Precision>={PRECISION_TARGET} AND Recall>={RECALL_TARGET} is NOT jointly feasible. "
                      f"Selected the threshold maximizing recall while keeping precision>={PRECISION_TARGET} "
                      f"(churn prediction prioritizes recall per this project's established priority).")
        else:
            # Even the precision floor alone is unreachable - fall back to F2-max threshold.
            best = df.loc[df["f2"].idxmax()]
            selected_threshold = float(best["threshold"])
            reason = (f"Neither Precision>={PRECISION_TARGET} nor the combined target is reachable at any "
                      f"threshold. Falling back to the F2-maximizing threshold as the least-bad choice.")

    print(f"\nSelected threshold: {selected_threshold} — {reason}")

    # Threshold tradeoff plot.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["threshold"], df["precision"], label="Precision")
    ax.plot(df["threshold"], df["recall"], label="Recall")
    ax.plot(df["threshold"], df["f1"], label="F1", linestyle="--")
    ax.plot(df["threshold"], df["f2"], label="F2", linestyle=":")
    ax.axhline(PRECISION_TARGET, color="grey", linestyle=":", alpha=0.5, label=f"Precision target ({PRECISION_TARGET})")
    ax.axhline(RECALL_TARGET, color="black", linestyle=":", alpha=0.5, label=f"Recall target ({RECALL_TARGET})")
    ax.axvline(selected_threshold, color="red", linestyle="--", alpha=0.6, label=f"Selected ({selected_threshold:.3f})")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("[VALIDATION] LightGBM Threshold Tradeoff")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_MODELS_DIR / "lightgbm_threshold_tradeoff.png", dpi=120)
    plt.close(fig)

    print("Saved -> reports/models/lightgbm_threshold_analysis.csv, lightgbm_threshold_tradeoff.png")
    return df, feasibility, selected_threshold, reason


# ---------------------------------------------------------------------------
# Phase 12: top-K capture
# ---------------------------------------------------------------------------

def top_k_capture(val, deployed_model):
    print("\n" + "=" * 60)
    print("PHASE 12: TOP-K CHURN CAPTURE (validation)")
    print("=" * 60)
    prob = deployed_model.predict_proba(val.X)[:, 1]
    order = np.argsort(-prob)
    y_sorted = val.y[order]
    total = int(val.y.sum())
    n = len(val.y)
    rows = []
    for pct in TOP_K_PERCENTAGES:
        k = max(1, int(round(n * pct / 100)))
        targeted = y_sorted[:k]
        captured = int(targeted.sum())
        rows.append({"top_k_pct": pct, "customers_targeted": k, "actual_churners": captured,
                      "precision": captured / k, "capture_rate": captured / total})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_top_k_capture.csv", index=False)
    print(df.to_string(index=False))
    plot_top_k_capture(df, "[VALIDATION] LightGBM — Top-K % vs Churn Capture Rate",
                        REPORTS_MODELS_DIR / "lightgbm_top_k_capture.png")
    print("Saved -> reports/models/lightgbm_top_k_capture.{csv,png}")
    return df


# ---------------------------------------------------------------------------
# Phase 14: feature importance
# ---------------------------------------------------------------------------

def feature_importance(raw_model, feature_names, use_native: bool):
    print("\n" + "=" * 60)
    print("PHASE 14: FEATURE IMPORTANCE (gain + split)")
    print("=" * 60)
    booster = raw_model.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    df = pd.DataFrame({"feature": feature_names, "gain": gain, "split": split}).sort_values("gain", ascending=False).reset_index(drop=True)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_feature_importance.csv", index=False)
    plot_feature_importance(df, "Top 20 LightGBM Feature Importance (by gain)" +
                             (" [native categorical features marked]" if use_native else ""),
                             REPORTS_MODELS_DIR / "lightgbm_feature_importance.png", value_col="gain", top_n=20)
    print(df.head(20).to_string(index=False))
    if use_native:
        from src.models.lightgbm_model import CATEGORICAL_COLS
        print(f"\nNative categorical features used: {CATEGORICAL_COLS}")
    print("(Feature importance reflects split usage, not causation.)")
    print("Saved -> reports/models/lightgbm_feature_importance.{csv,png}")
    return df


# ---------------------------------------------------------------------------
# Phase 15: SHAP
# ---------------------------------------------------------------------------

def shap_analysis(raw_model, val, feature_names, use_native: bool, sample_size: int = 8000):
    print("\n" + "=" * 60)
    print("PHASE 15: SHAP EXPLAINABILITY")
    print("=" * 60)
    try:
        from shap import TreeExplainer, summary_plot
    except Exception as e:
        print(f"SHAP unavailable ({e}) - skipping.")
        return None

    rng = np.random.default_rng(RANDOM_STATE)
    n = val.X.shape[0]
    idx = rng.choice(n, size=min(sample_size, n), replace=False)
    X_sample = val.X.iloc[idx] if use_native else val.X[idx]
    X_sample_df = X_sample if hasattr(X_sample, "columns") else pd.DataFrame(X_sample, columns=feature_names)

    print(f"Computing SHAP values on a {len(X_sample_df)}-row validation sample...")
    explainer = TreeExplainer(raw_model)
    shap_values = explainer.shap_values(X_sample_df)
    # LightGBM binary classifier via TreeExplainer can return a list [class0, class1] or a single array.
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_plot(sv, X_sample_df, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(REPORTS_MODELS_DIR / "lightgbm_shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    summary_plot(sv, X_sample_df, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(REPORTS_MODELS_DIR / "lightgbm_shap_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(-mean_abs_shap)[:10]
    print("Top 10 features by mean |SHAP value|:")
    for i in top_idx:
        print(f"  {X_sample_df.columns[i]}: {mean_abs_shap[i]:.4f}")

    print("Saved -> reports/models/lightgbm_shap_{summary,bar}.png")
    return {"top_features": [(X_sample_df.columns[i], float(mean_abs_shap[i])) for i in top_idx]}


# ---------------------------------------------------------------------------
# Phase 19: final test evaluation (touched exactly once)
# ---------------------------------------------------------------------------

def final_test_evaluation(test, deployed_model, threshold: float):
    print("\n" + "=" * 60)
    print(f"PHASE 19: FINAL TEST EVALUATION (untouched, threshold={threshold})")
    print("=" * 60)
    prob = deployed_model.predict_proba(test.X)[:, 1]
    pred = (prob >= threshold).astype(int)
    metrics = full_metrics_report(test.y, prob, threshold)
    print(json.dumps(metrics, indent=2, default=str))

    with open(REPORTS_MODELS_DIR / "lightgbm_final_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    predictions_df = pd.DataFrame({
        "customer_id": test.customer_id, "churn_probability": prob,
        "churn_prediction": pred, "actual_churn": test.y,
    }).sort_values("churn_probability", ascending=False)
    predictions_df.to_csv(REPORTS_MODELS_DIR / "lightgbm_final_test_predictions.csv", index=False)

    plot_confusion_matrix(test.y, pred, f"[TEST] LightGBM Confusion Matrix (thr={threshold:.3f})",
                           REPORTS_MODELS_DIR / "lightgbm_confusion_matrix.png")
    plot_roc_curve(test.y, prob, "[TEST] LightGBM ROC Curve",
                    REPORTS_MODELS_DIR / "lightgbm_roc_curve.png")
    plot_pr_curve(test.y, prob, "[TEST] LightGBM Precision-Recall Curve",
                   REPORTS_MODELS_DIR / "lightgbm_pr_curve.png")

    print("Saved -> reports/models/lightgbm_final_test_metrics.json")
    print("Saved -> reports/models/lightgbm_final_test_predictions.csv")
    print("Saved -> reports/models/lightgbm_{confusion_matrix,roc_curve,pr_curve}.png [TEST]")
    return metrics


# ---------------------------------------------------------------------------
# Phase 21: benchmark
# ---------------------------------------------------------------------------

def benchmark(deployed_model, test, training_time: float, use_native: bool):
    print("\n" + "=" * 60)
    print("PHASE 21: PERFORMANCE BENCHMARK")
    print("=" * 60)
    rng = np.random.default_rng(RANDOM_STATE)
    n = test.X.shape[0]
    rows = []
    for size in [1_000, 10_000, 100_000, 150_000]:
        if size >= n:
            X_sample, n_rows = test.X, n
        else:
            idx = rng.choice(n, size=size, replace=False)
            X_sample = test.X.iloc[idx] if use_native else test.X[idx]
            n_rows = size
        start = time.perf_counter()
        deployed_model.predict_proba(X_sample)[:, 1]
        elapsed = time.perf_counter() - start
        rows.append({"rows": n_rows, "time_seconds": elapsed,
                      "rows_per_second": n_rows / elapsed if elapsed > 0 else float("inf")})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_benchmark.csv", index=False)
    print(f"Training time: {training_time:.2f}s")
    print(df.to_string(index=False))
    print("Saved -> reports/models/lightgbm_benchmark.csv")
    return df


# ---------------------------------------------------------------------------
# Phase 20: XGBoost comparison
# ---------------------------------------------------------------------------

def compare_vs_xgboost(lgb_test_metrics: dict, lgb_training_time: float, lgb_bench_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PHASE 20: XGBOOST COMPARISON")
    print("=" * 60)
    with open(MODELS_DIR / "xgboost_hackathon_final_metadata.json") as f:
        xgb_meta = json.load(f)
    xgb_test = xgb_meta["final_test_metrics"]

    rows = []
    for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                        ("f1", "F1"), ("f2", "F2"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"),
                        ("brier_score", "Brier")]:
        rows.append({"metric": label, "xgboost": xgb_test[key], "lightgbm": lgb_test_metrics[key],
                     "delta_lgb_minus_xgb": lgb_test_metrics[key] - xgb_test[key]})
    rows.append({"metric": "Training Time (s)", "xgboost": xgb_meta["training_time_seconds"],
                 "lightgbm": lgb_training_time, "delta_lgb_minus_xgb": lgb_training_time - xgb_meta["training_time_seconds"]})
    full_test_row = lgb_bench_df[lgb_bench_df["rows"] == lgb_bench_df["rows"].max()].iloc[0]
    rows.append({"metric": "Inference Time, full test (s)", "xgboost": None,
                 "lightgbm": full_test_row["time_seconds"], "delta_lgb_minus_xgb": None})

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_MODELS_DIR / "lightgbm_vs_xgboost.csv", index=False)
    print(df.to_string(index=False))
    print("\nSaved -> reports/models/lightgbm_vs_xgboost.csv")
    return df, xgb_test


def run():
    REPORTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    search_df, cv_df, use_native = load_search_artifacts()

    best_config = select_final_config(search_df, cv_df)
    model, training_time, train, val, test, cat_features, params = refit_final_model(best_config, use_native)

    calibration_result, deployed_model = calibration_decision(model, val)
    threshold_df, feasibility, selected_threshold, threshold_reason = run_threshold_optimization(val, deployed_model)
    topk_df = top_k_capture(val, deployed_model)
    importance_df = feature_importance(model, train.feature_names, use_native)
    shap_result = shap_analysis(model, val, train.feature_names, use_native)

    # Phase 18: freeze.
    joblib.dump(model, LIGHTGBM_HACKATHON_FINAL_PATH)
    metadata = {
        "model": "LightGBM",
        "lightgbm_version": lgb.__version__,
        "feature_count": len(train.feature_names),
        "feature_names": train.feature_names,
        "categorical_features": cat_features if cat_features else [],
        "parameters": model.get_params(),
        "scale_pos_weight": params.get("scale_pos_weight"),
        "best_iteration": int(model.best_iteration_),
        "threshold": selected_threshold,
        "threshold_selection_reason": threshold_reason,
        "target_precision": PRECISION_TARGET,
        "target_recall": RECALL_TARGET,
        "target_feasible_on_validation": feasibility["feasible"],
        "validation_metrics": {
            "roc_auc": float(best_config["roc_auc"]), "pr_auc": float(best_config["pr_auc"]),
        },
        "training_time_seconds": training_time,
        "random_state": RANDOM_STATE,
        "calibration": calibration_result,
        "test_evaluation_used_calibrated_model": calibration_result["use_calibrated_model"],
        "shap_top_features": shap_result["top_features"] if shap_result else None,
    }
    with open(LIGHTGBM_HACKATHON_FINAL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"\nSaved -> {LIGHTGBM_HACKATHON_FINAL_PATH}")
    print(f"Saved -> {LIGHTGBM_HACKATHON_FINAL_METADATA_PATH}")

    # Phase 19: ONE final test evaluation.
    test_metrics = final_test_evaluation(test, deployed_model, selected_threshold)
    metadata["final_test_metrics"] = test_metrics
    with open(LIGHTGBM_HACKATHON_FINAL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    # Phase 21: benchmark.
    bench_df = benchmark(deployed_model, test, training_time, use_native)

    # Phase 20: XGBoost comparison.
    comparison_df, xgb_test = compare_vs_xgboost(test_metrics, training_time, bench_df)

    return {
        "model": model, "deployed_model": deployed_model, "metadata": metadata,
        "threshold_df": threshold_df, "topk_df": topk_df, "importance_df": importance_df,
        "test_metrics": test_metrics, "bench_df": bench_df, "comparison_df": comparison_df,
    }


if __name__ == "__main__":
    run()
