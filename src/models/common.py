"""Shared utilities for the model pipelines (XGBoost, Decision Tree, ...):
loading the Day-1 .npz splits and computing the metric set used across
baseline/tuning/threshold/final evaluation so it is computed identically
everywhere and across models."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR

REPORTS_MODELS_DIR = REPORTS_DIR / "models"

XGBOOST_BASELINE_PATH = MODELS_DIR / "xgboost_baseline.joblib"
XGBOOST_BASELINE_METADATA_PATH = MODELS_DIR / "xgboost_baseline_metadata.json"
XGBOOST_FINAL_PATH = MODELS_DIR / "xgboost_final.joblib"
XGBOOST_FINAL_CALIBRATED_PATH = MODELS_DIR / "xgboost_final_calibrated.joblib"
XGBOOST_METADATA_PATH = MODELS_DIR / "xgboost_metadata.json"
XGBOOST_FEATURE_NAMES_PATH = MODELS_DIR / "xgboost_feature_names.json"

DECISION_TREE_BASELINE_PATH = MODELS_DIR / "decision_tree_baseline.joblib"
DECISION_TREE_BASELINE_METADATA_PATH = MODELS_DIR / "decision_tree_baseline_metadata.json"
DECISION_TREE_FINAL_PATH = MODELS_DIR / "decision_tree_final.joblib"
DECISION_TREE_FINAL_CALIBRATED_PATH = MODELS_DIR / "decision_tree_final_calibrated.joblib"
DECISION_TREE_METADATA_PATH = MODELS_DIR / "decision_tree_metadata.json"
DECISION_TREE_FEATURE_NAMES_PATH = MODELS_DIR / "decision_tree_feature_names.json"
DECISION_TREE_STRUCTURE_PATH = MODELS_DIR / "decision_tree_structure.json"


def _load_deployed_model_generic(metadata_path, final_path, calibrated_path):
    """Load whichever model an evaluate.py decided to deploy — the raw final
    model, or a calibrated wrapper around it — based on the
    `test_evaluation_used_calibrated_model` flag persisted in the metadata.
    Single source of truth so predict/benchmark never diverge from what was
    actually evaluated on the test set."""
    import json

    import joblib

    with open(metadata_path) as f:
        metadata = json.load(f)
    use_calibrated = metadata.get("test_evaluation_used_calibrated_model", False)
    path = calibrated_path if use_calibrated else final_path
    return joblib.load(path), metadata


def load_deployed_model():
    """XGBoost's deployed model — see _load_deployed_model_generic."""
    return _load_deployed_model_generic(
        XGBOOST_METADATA_PATH, XGBOOST_FINAL_PATH, XGBOOST_FINAL_CALIBRATED_PATH
    )


def load_deployed_decision_tree_model():
    """Decision Tree's deployed model — see _load_deployed_model_generic."""
    return _load_deployed_model_generic(
        DECISION_TREE_METADATA_PATH, DECISION_TREE_FINAL_PATH, DECISION_TREE_FINAL_CALIBRATED_PATH
    )


@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    customer_id: np.ndarray
    feature_names: list[str]


def load_split(name: str) -> Split:
    """Load one of train/validation/test from data/processed/<name>.npz.
    Structure verified directly from the Day-1 artifacts: dense float32 X,
    int8 binary y, object customer_id, feature_names identical (and in the
    same order) across all three splits."""
    path = PROCESSED_DIR / f"{name}.npz"
    data = np.load(path, allow_pickle=True)
    return Split(
        X=data["X"],
        y=data["y"].astype(np.int64),
        customer_id=data["customer_id"],
        feature_names=[str(f) for f in data["feature_names"]],
    )


def verify_feature_order(*splits: Split) -> list[str]:
    """Fail loudly if the splits don't agree on feature names/order rather
    than silently trusting Day-1's guarantee."""
    reference = splits[0].feature_names
    for s in splits[1:]:
        if s.feature_names != reference:
            raise ValueError("Feature order mismatch between splits — refusing to proceed.")
    return reference


def classification_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = fbeta_score(y_true, y_pred, beta=1, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = accuracy_score(y_true, y_pred)

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "predicted_churn_pct": float(y_pred.mean() * 100),
        "actual_churn_captured": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def threshold_independent_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
    }


def full_metrics_report(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    report = threshold_independent_metrics(y_true, y_prob)
    report.update(classification_metrics_at_threshold(y_true, y_prob, threshold))
    return report
