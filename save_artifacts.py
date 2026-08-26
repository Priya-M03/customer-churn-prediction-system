"""
Run this ONCE in your training environment (where `lightgbm` is installed)
to convert the audited model artifacts into the production ml-service/model/
structure. Does not retrain anything - purely repackages what's already
trained and frozen.

Input (already exist from your training pipeline):
    lightgbm_hackathon_final_calibrated.joblib
    preprocessor.joblib
    lightgbm_hackathon_final_metadata.json

Output (written to ml-service/model/):
    lightgbm_model.txt          - raw booster, LightGBM native format
    calibrator.json             - isotonic calibration mapping (x/y breakpoints)
    preprocessing_pipeline.pkl  - the ColumnTransformer (copied, renamed)
    feature_metadata.json       - feature names/order/types/encoding
    model_metadata.json         - version, metrics, threshold, hyperparams

Usage:
    python save_artifacts.py \
        --calibrated-model lightgbm_hackathon_final_calibrated.joblib \
        --preprocessor preprocessor.joblib \
        --metadata lightgbm_hackathon_final_metadata.json \
        --outdir ml-service/model
"""

import argparse
import json
import shutil
from pathlib import Path

import joblib


def extract_isotonic_calibrator(calibrated_model):
    """CalibratedClassifierCV (isotonic) stores one _CalibratedClassifier per
    CV fold internally; for our case it was fit once on the full validation
    set (not cross-validated), so there's exactly one calibrator to extract.
    Pulls out the fitted step-function as plain x/y arrays - no sklearn
    object needs to survive a version bump to use this at inference."""
    calibrated_classifiers = calibrated_model.calibrated_classifiers_
    if len(calibrated_classifiers) != 1:
        raise ValueError(
            f"Expected exactly 1 calibrated classifier (single fit, not CV), "
            f"found {len(calibrated_classifiers)}. Inspect calibrated_model.calibrated_classifiers_ "
            f"manually before proceeding - the extraction logic below assumes a single fold."
        )
    calibrator = calibrated_classifiers[0].calibrators[0]  # IsotonicRegression, binary -> 1 calibrator
    return {
        "method": "isotonic",
        "x_thresholds": calibrator.X_thresholds_.tolist(),
        "y_thresholds": calibrator.y_thresholds_.tolist(),
        "y_min": float(calibrator.y_min) if calibrator.y_min is not None else 0.0,
        "y_max": float(calibrator.y_max) if calibrator.y_max is not None else 1.0,
    }


def get_raw_booster_and_lgbm_model(calibrated_model):
    """Unwrap CalibratedClassifierCV(FrozenEstimator(LGBMClassifier)) down to
    the underlying LGBMClassifier so its booster can be saved natively."""
    base = calibrated_model.calibrated_classifiers_[0].estimator
    # FrozenEstimator wraps the real estimator in `.estimator`
    lgbm_model = base.estimator if hasattr(base, "estimator") else base
    return lgbm_model.booster_, lgbm_model


def build_feature_metadata(preprocessor) -> dict:
    """Everything the FastAPI service needs to reconstruct the exact
    train-time feature vector from raw customer input, without re-deriving
    it from scratch or guessing at encoding order."""
    numeric_cols = list(preprocessor.transformers_[0][2])
    categorical_cols = list(preprocessor.transformers_[1][2])

    num_pipeline = preprocessor.named_transformers_["num"]
    imputer = num_pipeline.named_steps["imputer"]
    scaler = num_pipeline.named_steps["scaler"]

    cat_pipeline = preprocessor.named_transformers_["cat"]
    encoder = cat_pipeline.named_steps["encoder"]

    return {
        "raw_input_columns_required": numeric_cols + categorical_cols,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "engineered_features_required": [
            "avg_monthly_spend", "complaint_per_month", "service_calls_per_month",
            "late_payment_ratio", "interaction_recency", "signup_year",
            "signup_month", "signup_quarter",
        ],
        "engineered_feature_formulas": {
            "avg_monthly_spend": "totalcharges / tenure",
            "complaint_per_month": "num_complaints / tenure",
            "service_calls_per_month": "num_service_calls / tenure",
            "late_payment_ratio": "late_payments / tenure",
            "interaction_recency": "days_since_last_interaction / (tenure * 30 + 1)",
            "signup_year": "year(signup_date)",
            "signup_month": "month(signup_date)",
            "signup_quarter": "quarter(signup_date)",
        },
        "imputation_medians": dict(zip(numeric_cols, imputer.statistics_.tolist())),
        "missing_indicator_columns": [
            c for c, ind in zip(numeric_cols, imputer.indicator_.features_) if True
        ] if hasattr(imputer, "indicator_") and imputer.indicator_ is not None else [],
        "scaler_mean": dict(zip(numeric_cols, scaler.mean_.tolist())),
        "scaler_scale": dict(zip(numeric_cols, scaler.scale_.tolist())),
        "categorical_categories": {
            col: cats.tolist() for col, cats in zip(categorical_cols, encoder.categories_)
        },
        "output_feature_order": preprocessor.get_feature_names_out().tolist(),
        "output_feature_count": len(preprocessor.get_feature_names_out()),
    }


def build_model_metadata(training_metadata: dict, feature_count: int) -> dict:
    """Trim the training-time metadata down to what the serving layer
    actually needs, in the shape your project spec asked for."""
    return {
        "model_version": "lightgbm-1.0.0",
        "algorithm": "LightGBM (calibrated)",
        "training_date": training_metadata.get("training_date", "UNKNOWN - fill in from training run logs"),
        "lightgbm_version": training_metadata.get("lightgbm_version"),
        "feature_count": feature_count,
        "hyperparameters": training_metadata.get("parameters"),
        "scale_pos_weight": training_metadata.get("scale_pos_weight"),
        "best_iteration": training_metadata.get("best_iteration"),
        "classification_threshold": training_metadata.get("threshold"),
        "risk_thresholds": {
            "low_max": 0.081,   # placeholder - see note below, set via business/validation review
            "medium_max": 0.5,  # placeholder
        },
        "calibration": {
            "method": "isotonic",
            "applied": True,
            "improvement_pct": training_metadata.get("calibration", {}).get("improvement_pct"),
        },
        "validation_metrics": training_metadata.get("validation_metrics"),
        "final_test_metrics": training_metadata.get("final_test_metrics"),
        "random_state": training_metadata.get("random_state"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrated-model", required=True)
    parser.add_argument("--preprocessor", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--outdir", default="ml-service/model")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.calibrated_model} ...")
    calibrated_model = joblib.load(args.calibrated_model)

    print("Extracting raw booster ...")
    booster, lgbm_model = get_raw_booster_and_lgbm_model(calibrated_model)
    booster_path = outdir / "lightgbm_model.txt"
    booster.save_model(str(booster_path))
    print(f"  -> {booster_path}")

    print("Extracting isotonic calibrator ...")
    calibrator_dict = extract_isotonic_calibrator(calibrated_model)
    calibrator_path = outdir / "calibrator.json"
    with open(calibrator_path, "w") as f:
        json.dump(calibrator_dict, f, indent=2)
    print(f"  -> {calibrator_path}")

    print(f"Copying preprocessor from {args.preprocessor} ...")
    preprocessor = joblib.load(args.preprocessor)
    pipeline_path = outdir / "preprocessing_pipeline.pkl"
    shutil.copy(args.preprocessor, pipeline_path)
    print(f"  -> {pipeline_path}")

    print("Building feature_metadata.json ...")
    feature_metadata = build_feature_metadata(preprocessor)
    feature_metadata_path = outdir / "feature_metadata.json"
    with open(feature_metadata_path, "w") as f:
        json.dump(feature_metadata, f, indent=2)
    print(f"  -> {feature_metadata_path}")

    print("Building model_metadata.json ...")
    with open(args.metadata) as f:
        training_metadata = json.load(f)
    model_metadata = build_model_metadata(training_metadata, feature_metadata["output_feature_count"])
    model_metadata_path = outdir / "model_metadata.json"
    with open(model_metadata_path, "w") as f:
        json.dump(model_metadata, f, indent=2)
    print(f"  -> {model_metadata_path}")

    print("\nDone. ml-service/model/ is ready to load at FastAPI startup.")
    print("NOTE: risk_thresholds in model_metadata.json are placeholders - "
          "set LOW/MEDIUM/HIGH cutoffs from a real validation-set review (Section 19 of the spec), "
          "not left as-is.")


if __name__ == "__main__":
    main()
