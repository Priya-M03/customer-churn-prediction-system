"""Lightweight tests for the LightGBM churn pipeline.

Small synthetic fixture (no 1M-row training inside pytest). Artifact tests
require `python -m src.models.lightgbm_train` and
`python -m src.models.lightgbm_evaluate` to have already run; skipped
gracefully otherwise.
"""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pytest

from src.config import RANDOM_STATE
from src.models.lightgbm_model import LIGHTGBM_HACKATHON_FINAL_METADATA_PATH, LIGHTGBM_HACKATHON_FINAL_PATH


@pytest.fixture
def small_dataset():
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(size=(300, 10)).astype("float32")
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


# 1. Model initialization
def test_model_initializes():
    model = lgb.LGBMClassifier(objective="binary", random_state=RANDOM_STATE, verbose=-1)
    assert model is not None


# 2. Training
def test_model_trains(small_dataset):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    assert hasattr(model, "booster_")


# 3. predict_proba
def test_predict_proba_works(small_dataset):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    assert probs.shape[0] == X.shape[0]


# 4. Probability range
def test_probability_range(small_dataset):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    assert (probs >= 0).all() and (probs <= 1).all()


# 5. Feature count
def test_feature_count(small_dataset):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    assert model.n_features_in_ == X.shape[1]


# 6. Threshold logic
def test_threshold_logic(small_dataset):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    low_thr_preds = (probs >= 0.01).astype(int).sum()
    high_thr_preds = (probs >= 0.99).astype(int).sum()
    assert low_thr_preds >= high_thr_preds


# 7. Model save/load
def test_model_save_load(small_dataset, tmp_path):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    np.testing.assert_allclose(model.predict_proba(X), reloaded.predict_proba(X))


# 9. Prediction shape
def test_prediction_shape(small_dataset):
    X, y = small_dataset
    model = lgb.LGBMClassifier(objective="binary", n_estimators=20, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape
    assert set(np.unique(preds)) <= {0, 1}


# 8. Metadata / saved artifacts
@pytest.mark.skipif(not LIGHTGBM_HACKATHON_FINAL_PATH.exists(), reason="Run `python -m src.models.lightgbm_evaluate` first")
def test_saved_model_loads():
    model = joblib.load(LIGHTGBM_HACKATHON_FINAL_PATH)
    assert hasattr(model, "predict_proba")


@pytest.mark.skipif(not LIGHTGBM_HACKATHON_FINAL_METADATA_PATH.exists(), reason="Run `python -m src.models.lightgbm_evaluate` first")
def test_metadata_valid_and_feature_count():
    with open(LIGHTGBM_HACKATHON_FINAL_METADATA_PATH) as f:
        metadata = json.load(f)
    assert metadata["model"] == "LightGBM"
    assert metadata["feature_count"] == 57
    assert len(metadata["feature_names"]) == 57
    assert "threshold" in metadata
    assert metadata["random_state"] == RANDOM_STATE


@pytest.mark.skipif(not LIGHTGBM_HACKATHON_FINAL_PATH.exists(), reason="Run `python -m src.models.lightgbm_evaluate` first")
def test_saved_model_feature_count_matches_metadata():
    model = joblib.load(LIGHTGBM_HACKATHON_FINAL_PATH)
    with open(LIGHTGBM_HACKATHON_FINAL_METADATA_PATH) as f:
        metadata = json.load(f)
    assert model.n_features_in_ == metadata["feature_count"]
