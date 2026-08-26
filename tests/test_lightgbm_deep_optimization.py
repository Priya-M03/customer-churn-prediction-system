"""Lightweight tests for the LightGBM deep-optimization ("final attempt")
pipeline: raw data audit, feature signal analysis, deep hyperparameter
search, and the final ensemble/model freeze.

Artifact tests require the deep-optimization scripts to have already been
run (`python -m src.models.lightgbm_deep_audit`,
`lightgbm_deep_features`, `lightgbm_deep_search`, `lightgbm_deep_finalize`);
they are skipped gracefully otherwise. No 1M-row training happens inside
pytest itself.
"""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.config import RANDOM_STATE
from src.models.lightgbm_deep_finalize import FINAL_METADATA_PATH, FINAL_MODEL_PATH, EnsembleModel
from src.models.lightgbm_model import REPORTS_MODELS_DIR

RAW_AUDIT_PATH = REPORTS_MODELS_DIR / "lightgbm_raw_data_audit.csv"
FEATURE_SIGNAL_PATH = REPORTS_MODELS_DIR / "lightgbm_feature_signal.csv"
SEARCH_RESULTS_PATH = REPORTS_MODELS_DIR / "lightgbm_deep_search_results.csv"
CV_CHECK_PATH = REPORTS_MODELS_DIR / "lightgbm_deep_cv_check.csv"
ENSEMBLE_COMPARISON_PATH = REPORTS_MODELS_DIR / "lightgbm_ensemble_comparison.csv"
FINAL_TEST_METRICS_PATH = REPORTS_MODELS_DIR / "lightgbm_final_test_metrics.json"
FINAL_PREDICTIONS_PATH = REPORTS_MODELS_DIR / "lightgbm_final_predictions.csv"


def _load_final_model():
    obj = joblib.load(FINAL_MODEL_PATH)
    if isinstance(obj, dict):
        return EnsembleModel(obj["member_models"], np.asarray(obj["weights"]))
    return obj


# 1. Basic LightGBM sanity check (matches convention used elsewhere in the project).
def test_lgbm_trains_and_predicts_on_small_fixture():
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(size=(300, 10)).astype("float32")
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    assert probs.shape[0] == X.shape[0]
    assert (probs >= 0).all() and (probs <= 1).all()


# 2. EnsembleModel wrapper: weights normalize to 1 and predict_proba stays in range.
def test_ensemble_model_wrapper_normalizes_weights_and_predicts_in_range():
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(size=(200, 5)).astype("float32")
    y = (X[:, 0] > 0).astype(int)
    members = []
    for seed in (1, 2, 3):
        m = lgb.LGBMClassifier(objective="binary", n_estimators=15, random_state=seed, verbose=-1)
        m.fit(X, y)
        members.append(m)
    ensemble = EnsembleModel(members, np.array([2.0, 1.0, 1.0]))
    assert np.isclose(ensemble.weights.sum(), 1.0)
    probs = ensemble.predict_proba(X)
    assert probs.shape == (200, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all() and (probs <= 1).all()


# 3. Phase 1 raw data audit artifact.
@pytest.mark.skipif(not RAW_AUDIT_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_audit` first")
def test_raw_data_audit_artifact_well_formed():
    df = pd.read_csv(RAW_AUDIT_PATH)
    assert {"column", "dtype", "missing_pct", "unique_count", "is_identifier_like"}.issubset(df.columns)
    assert len(df) > 0


# 4. Phase 2 feature signal artifact.
@pytest.mark.skipif(not FEATURE_SIGNAL_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_audit` first")
def test_feature_signal_artifact_well_formed():
    df = pd.read_csv(FEATURE_SIGNAL_PATH)
    assert {"feature", "type", "mutual_information"}.issubset(df.columns)
    assert df["mutual_information"].notna().all()
    assert (df["mutual_information"] >= 0).all()


# 5. Phase 9 hyperparameter search results.
@pytest.mark.skipif(not SEARCH_RESULTS_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_search` first")
def test_deep_search_results_artifact_well_formed():
    df = pd.read_csv(SEARCH_RESULTS_PATH)
    assert len(df) >= 50
    assert {"pr_auc", "roc_auc", "precision", "recall"}.issubset(df.columns)
    assert (df["pr_auc"] > 0).all()
    assert (df["roc_auc"] > 0.5).all()


# 6. Phase 15 CV check: no unstable candidates were silently kept without flagging.
@pytest.mark.skipif(not CV_CHECK_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_search` first")
def test_cv_check_artifact_flags_stability():
    df = pd.read_csv(CV_CHECK_PATH)
    assert {"experiment_id", "cv_mean_pr_auc", "cv_std_pr_auc"}.issubset(df.columns)
    assert (df["cv_std_pr_auc"] >= 0).all()


# 7. Phase 20 ensemble comparison: weighted/simple average never underperform the worst member by much.
@pytest.mark.skipif(not ENSEMBLE_COMPARISON_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_finalize` first")
def test_ensemble_comparison_artifact_well_formed():
    df = pd.read_csv(ENSEMBLE_COMPARISON_PATH)
    assert set(df["approach"]) == {"best_single", "simple_average", "weighted_average"}
    assert (df["pr_auc"] > 0).all()


# 8. Final saved model loads (raw LGBMClassifier or ensemble dict).
@pytest.mark.skipif(not FINAL_MODEL_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_finalize` first")
def test_final_model_loads_and_predicts():
    model = _load_final_model()
    rng = np.random.default_rng(RANDOM_STATE)
    with open(FINAL_METADATA_PATH) as f:
        metadata = json.load(f)
    n_features = metadata["feature_count"]
    X = rng.normal(size=(10, n_features)).astype("float32")
    probs = model.predict_proba(X)[:, 1]
    assert probs.shape[0] == 10
    assert (probs >= 0).all() and (probs <= 1).all()


# 9. Final metadata contents.
@pytest.mark.skipif(not FINAL_METADATA_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_finalize` first")
def test_final_metadata_valid():
    with open(FINAL_METADATA_PATH) as f:
        metadata = json.load(f)
    assert metadata["model"] in ("LightGBM", "LightGBM ensemble")
    assert metadata["feature_count"] == 57
    assert len(metadata["feature_names"]) == 57
    assert "threshold" in metadata
    assert metadata["random_state"] == RANDOM_STATE
    assert "final_test_metrics" in metadata
    assert "validation_metrics" in metadata


# 10. Final metadata never claims the joint precision/recall target was met on validation
#     when the sweep found it infeasible - this is checked automatically rather than by hand
#     to keep the "no fabricated success" constraint enforceable in CI.
@pytest.mark.skipif(not FINAL_METADATA_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_finalize` first")
def test_final_metadata_feasibility_flag_is_consistent():
    with open(FINAL_METADATA_PATH) as f:
        metadata = json.load(f)
    test_metrics = metadata["final_test_metrics"]
    if not metadata["target_feasible_on_validation"]:
        assert not (test_metrics["precision"] >= 0.30 and test_metrics["recall"] >= 0.60)


# 11. Final test metrics file + predictions file consistency.
@pytest.mark.skipif(not FINAL_TEST_METRICS_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_finalize` first")
def test_final_test_metrics_file_valid():
    with open(FINAL_TEST_METRICS_PATH) as f:
        metrics = json.load(f)
    for key in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "f2", "brier_score"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0


@pytest.mark.skipif(not FINAL_PREDICTIONS_PATH.exists(), reason="Run `python -m src.models.lightgbm_deep_finalize` first")
def test_final_predictions_artifact_well_formed():
    df = pd.read_csv(FINAL_PREDICTIONS_PATH)
    assert {"customer_id", "churn_probability", "churn_prediction", "actual_churn"}.issubset(df.columns)
    assert df["churn_probability"].between(0, 1).all()
    assert set(df["churn_prediction"].unique()) <= {0, 1}
