from typing import Dict, Any
import numpy as np
import pandas as pd

from .model_loader import load_model


def build_dataframe_from_raw(raw: Dict[str, Any], raw_cols: list[str]) -> pd.DataFrame:
    # Ensure order and include all raw columns
    return pd.DataFrame([{c: raw.get(c) for c in raw_cols}])


def predict_one(artifacts: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    pre = artifacts.get("preprocessor")
    booster = artifacts.get("booster")
    calibrator = artifacts.get("calibrator")
    raw_cols = artifacts.get("raw_input_columns_required")
    out_names = artifacts.get("feature_names")

    if raw_cols is None:
        raise RuntimeError("raw_input_columns_required missing in feature metadata")

    df = build_dataframe_from_raw(raw, raw_cols)

    if pre is None:
        raise RuntimeError("preprocessor not available")

    X = pre.transform(df)

    if booster is None:
        raise RuntimeError("booster not available")

    prob = float(booster.predict(X)[0])

    calibrated = None
    if calibrator is not None:
        x = np.array(calibrator["x_thresholds"])
        y = np.array(calibrator["y_thresholds"])
        calibrated = float(np.interp(prob, x, y))

    # Explain: try SHAP TreeExplainer, fallback to LightGBM pred_contrib
    contribs = None
    try:
        import shap
        explainer = shap.TreeExplainer(booster)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_arr = np.array(shap_vals[1])[0]
        else:
            shap_arr = np.array(shap_vals)[0]
        contribs = shap_arr
    except Exception:
        try:
            contribs_full = booster.predict(X, pred_contrib=True)[0]
            contribs = contribs_full[:-1]
        except Exception:
            contribs = np.zeros(len(out_names) if out_names is not None else X.shape[1])

    def _parse_output_feature(name: str):
        if name.startswith("num__"):
            return (name.replace("num__", ""), None)
        if name.startswith("cat__"):
            rest = name.replace("cat__", "")
            if "_" in rest:
                feat, cat = rest.split("_", 1)
                return (feat, cat)
        return (name, None)

    def _explain_contributions(raw_dict, out_feature_names, contribs_arr, top_k=5):
        abs_vals = np.abs(contribs_arr)
        idx_sorted = np.argsort(-abs_vals)
        pos = []
        neg = []
        for idx in idx_sorted:
            val = float(contribs_arr[idx])
            if val == 0:
                continue
            name = out_feature_names[idx]
            feat, cat = _parse_output_feature(name)
            raw_val = raw_dict.get(feat) if cat is None else cat
            item = {"feature": feat, "value": raw_val, "shap_value": val, "direction": "increases_churn" if val > 0 else "decreases_churn"}
            if val > 0 and len(pos) < top_k:
                pos.append(item)
            if val < 0 and len(neg) < top_k:
                neg.append(item)
            if len(pos) >= top_k and len(neg) >= top_k:
                break
        return {"top_positive_factors": pos, "top_negative_factors": neg}

    explanation = None
    if out_names is not None and contribs is not None:
        explanation = _explain_contributions(raw, out_names, np.array(contribs), top_k=5)

    return {"raw_probability": prob, "calibrated_probability": calibrated, "explanation": explanation}
