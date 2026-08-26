"""Shared data loading and utilities for the LightGBM churn pipeline.

Two feature representations are supported for the Phase 4 comparison:

- Representation A: the existing Day-1 57-feature one-hot-encoded matrix
  (identical to what XGBoost uses) - loaded via src.models.common.load_split.
- Representation B: LightGBM-native categorical handling. Numeric columns are
  passed as-is (including their real NaNs - LightGBM handles missing values
  internally, so no imputation is applied here, unlike representation A's
  imputed+one-hot matrix). The 6 categorical columns are passed as pandas
  `category` dtype and declared via `categorical_feature`, avoiding a
  one-hot expansion LightGBM doesn't need.

This module does NOT modify src/preprocessing.py or any existing XGBoost
file - it reads the same Day-1 readable CSVs (data/processed/{split}.csv)
independently.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ID_COL, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, TARGET_COL

REPORTS_MODELS_DIR = REPORTS_DIR / "models"

CATEGORICAL_COLS = ["gender", "education", "marital_status", "contract", "payment_method", "paperless_billing"]


@dataclass
class NativeSplit:
    X: pd.DataFrame  # kept as a DataFrame (not ndarray) so LightGBM sees category dtypes
    y: np.ndarray
    customer_id: np.ndarray
    feature_names: list[str]
    categorical_features: list[str]


def load_readable(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{name}.csv")


def load_native_split(name: str, category_dtypes: dict | None = None) -> tuple[NativeSplit, dict]:
    """Load one split in LightGBM-native representation (Representation B).

    `category_dtypes`: if provided (a dict of column -> pandas CategoricalDtype),
    reuse these exact categories (fit on train) so validation/test never
    introduce categories unseen in training - the categorical analogue of
    "fit only on train". If None, categories are derived from this split's
    own data (only correct to do for the train split itself).
    """
    df = load_readable(name)
    feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL)]

    X = df[feature_cols].copy()
    if category_dtypes is None:
        category_dtypes = {}
        for col in CATEGORICAL_COLS:
            X[col] = X[col].astype("category")
            category_dtypes[col] = X[col].dtype
    else:
        for col in CATEGORICAL_COLS:
            X[col] = X[col].astype(category_dtypes[col])

    # Numeric columns: cast to float32 for memory, leave NaNs as-is (native handling).
    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    for col in numeric_cols:
        X[col] = X[col].astype("float32")

    split = NativeSplit(
        X=X, y=df[TARGET_COL].to_numpy(), customer_id=df[ID_COL].to_numpy(),
        feature_names=feature_cols, categorical_features=CATEGORICAL_COLS,
    )
    return split, category_dtypes


def load_native_splits() -> tuple[NativeSplit, NativeSplit, NativeSplit]:
    train, category_dtypes = load_native_split("train")
    val, _ = load_native_split("validation", category_dtypes)
    test, _ = load_native_split("test", category_dtypes)
    return train, val, test


LIGHTGBM_BASELINE_PATH = MODELS_DIR / "lightgbm_baseline.joblib"
LIGHTGBM_HACKATHON_FINAL_PATH = MODELS_DIR / "lightgbm_hackathon_final.joblib"
LIGHTGBM_HACKATHON_FINAL_CALIBRATED_PATH = MODELS_DIR / "lightgbm_hackathon_final_calibrated.joblib"
LIGHTGBM_HACKATHON_FINAL_METADATA_PATH = MODELS_DIR / "lightgbm_hackathon_final_metadata.json"
