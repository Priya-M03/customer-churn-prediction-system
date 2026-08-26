import pytest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parents[1].resolve()
ML_SERVICE_ROOT = PROJECT_ROOT / "ml-service"
sys.path.insert(0, str(ML_SERVICE_ROOT))

from fastapi.testclient import TestClient
import app.main as app_main
from app.predictor import predict_one
import pandas as pd


@pytest.fixture(scope="module")
def client():
    # Using TestClient as a context manager runs the app's real
    # @app.on_event("startup") handler (the same one Node's FastAPI process
    # runs), so this exercises actual startup/artifact-loading behavior
    # instead of pre-populating app.state.artifacts by hand.
    with TestClient(app_main.app) as c:
        yield c


@pytest.fixture(scope="module")
def sample_row():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/validation.csv")
    r = df.iloc[0].to_dict()
    cid = r.pop("customer_id")
    r.pop("churn", None)
    for k, v in list(r.items()):
        if pd.isna(v):
            r[k] = None
    return cid, r


def test_model_loaded(client):
    arts = app_main.app.state.artifacts
    assert arts.get("booster") is not None
    assert arts.get("preprocessor") is not None
    assert isinstance(arts.get("feature_names"), list)


def test_valid_prediction_matches_direct(client, sample_row):
    cid, features = sample_row
    resp = client.post('/predict', json={"customer_id": cid, "features": features})
    assert resp.status_code == 200
    arts = app_main.app.state.artifacts
    direct = predict_one(arts, features)
    api_prob = resp.json().get("calibrated_probability") or resp.json().get("raw_probability")
    direct_prob = direct.get("calibrated_probability") or direct.get("raw_probability")
    assert pytest.approx(api_prob, rel=1e-6) == direct_prob


def test_probability_range(client, sample_row):
    cid, features = sample_row
    resp = client.post('/predict', json={"customer_id": cid, "features": features})
    body = resp.json()
    assert 0.0 <= body["raw_probability"] <= 1.0
    if body["calibrated_probability"] is not None:
        assert 0.0 <= body["calibrated_probability"] <= 1.0


def test_threshold_application(client, sample_row):
    cid, features = sample_row
    resp = client.post('/predict', json={"customer_id": cid, "features": features})
    body = resp.json()
    threshold = body["threshold"]
    prob = body["calibrated_probability"] if body["calibrated_probability"] is not None else body["raw_probability"]
    assert body["prediction"] == (1 if prob >= threshold else 0)


def test_shap_explanation_present(client, sample_row):
    cid, features = sample_row
    resp = client.post('/predict', json={"customer_id": cid, "features": features})
    body = resp.json()
    assert "explanation" in body and isinstance(body["explanation"], dict)


def test_invalid_input_missing_field(client, sample_row):
    cid, features = sample_row
    f2 = dict(features)
    f2.pop('age', None)
    resp = client.post('/predict', json={"customer_id": cid, "features": f2})
    assert resp.status_code == 400


def test_invalid_input_extra_field(client, sample_row):
    cid, features = sample_row
    f2 = dict(features)
    f2['unexpected'] = 1
    resp = client.post('/predict', json={"customer_id": cid, "features": f2})
    assert resp.status_code == 400


def test_churn_rejected_as_input_feature(client, sample_row):
    cid, features = sample_row
    f2 = dict(features)
    f2['churn'] = 1
    resp = client.post('/predict', json={"customer_id": cid, "features": f2})
    assert resp.status_code == 400


def test_customer_id_is_genuinely_optional(client, sample_row):
    # Regression test: the frontend's Customer ID field is optional, and
    # when left blank the browser -> Node -> FastAPI request omits the
    # customer_id key entirely (JSON.stringify drops undefined values).
    # This must NOT be rejected — it previously 422'd under the old root
    # app/ schema (Optional[str] with no default is *required* under
    # Pydantic v2), which the test suite never caught because every test
    # payload happened to include a customer_id.
    _, features = sample_row
    resp = client.post('/predict', json={"features": features})
    assert resp.status_code == 200
    assert resp.json()["customer_id"] is None
