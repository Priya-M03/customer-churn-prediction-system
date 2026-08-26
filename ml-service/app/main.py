from fastapi import FastAPI, HTTPException
from .model_loader import load_model
from .predictor import predict_one
from .schemas import PredictRequest, PredictResponse
from pathlib import Path

MODEL_DIR = Path(__file__).parents[1] / "model"

app = FastAPI(title="Churn model service")


@app.on_event("startup")
def startup_event():
    app.state.artifacts = load_model(MODEL_DIR)
    if app.state.artifacts.get("feature_names") is None:
        raise RuntimeError("feature metadata missing in ml-service/model")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # Validate input keys exactly match required raw input columns. Ported
    # from the (previously untested-against-real-traffic) root app/main.py,
    # with the customer_id-required regression fixed: customer_id stays
    # genuinely optional (see schemas.py) because the frontend's "optional"
    # Customer ID field is routinely omitted, and Node then sends a request
    # with no customer_id key at all.
    raw_cols = app.state.artifacts.get("raw_input_columns_required")
    if raw_cols is None:
        raise HTTPException(status_code=500, detail="Model raw input schema missing")

    provided = set(req.features.keys())
    required = set(raw_cols)
    if "churn" in provided:
        raise HTTPException(status_code=400, detail="'churn' must not be provided as an input feature")
    if req.customer_id and req.customer_id in req.features:
        raise HTTPException(status_code=400, detail="customer_id must not be included in features")

    missing = required - provided
    extra = provided - required
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required fields: {sorted(list(missing))}")
    if extra:
        raise HTTPException(status_code=400, detail=f"Unexpected fields present: {sorted(list(extra))}")

    try:
        out = predict_one(app.state.artifacts, req.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    raw_prob = out.get("raw_probability")
    calib_prob = out.get("calibrated_probability")

    meta = app.state.artifacts.get("model_metadata", {}) or {}
    threshold = float(meta.get("classification_threshold", 0.5))

    prob_for_decision = calib_prob if calib_prob is not None else raw_prob
    prediction = 1 if prob_for_decision >= threshold else 0

    # risk thresholds from metadata if present
    risk_cut = meta.get("risk_thresholds", {"low_max": threshold, "medium_max": 0.5})
    low_max = float(risk_cut.get("low_max", threshold))
    medium_max = float(risk_cut.get("medium_max", 0.5))

    if prob_for_decision <= low_max:
        risk = "LOW"
    elif prob_for_decision <= medium_max:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    explanation = out.get("explanation")

    resp = {
        "customer_id": req.customer_id,
        "raw_probability": raw_prob,
        "calibrated_probability": calib_prob,
        "threshold": threshold,
        "prediction": prediction,
        "risk_level": risk,
        "model_version": meta.get("model_version"),
        "explanation": explanation,
    }
    return resp
