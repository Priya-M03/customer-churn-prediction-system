"""Model loader for the canonical ml-service.app package.
"""
import json
from pathlib import Path
from typing import Dict

import joblib

try:
    import lightgbm as lgb
except Exception:
    lgb = None


def load_model(model_dir: str | Path) -> Dict[str, object]:
    model_dir = Path(model_dir)
    out = {"booster": None, "preprocessor": None, "feature_names": None, "model_metadata": None, "calibrator": None}

    fm = model_dir / "feature_metadata.json"
    if fm.exists():
        with fm.open("r", encoding="utf-8") as f:
            feature_metadata = json.load(f)
        out["feature_names"] = feature_metadata.get("output_feature_order")
        out["raw_input_columns_required"] = feature_metadata.get("raw_input_columns_required")
        out["imputation_medians"] = feature_metadata.get("imputation_medians")

    pre = model_dir / "preprocessing_pipeline.pkl"
    if pre.exists():
        out["preprocessor"] = joblib.load(pre)

    meta = model_dir / "model_metadata.json"
    if meta.exists():
        with meta.open("r", encoding="utf-8") as f:
            out["model_metadata"] = json.load(f)

    calib = model_dir / "calibrator.json"
    if calib.exists():
        with calib.open("r", encoding="utf-8") as f:
            out["calibrator"] = json.load(f)

    booster_path = model_dir / "lightgbm_model.txt"
    if booster_path.exists() and lgb is not None:
        try:
            out["booster"] = lgb.Booster(model_file=str(booster_path))
        except Exception:
            out["booster"] = None

    return out
