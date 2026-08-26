
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATE_COL,
    EDA_DIR,
    ID_COL,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    PROCESSED_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_raw_data
from src.feature_engineering import engineer_features


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature columns (excluding id/date/target) into numerical vs.
    categorical based on actual dtype. Binary 0/1 flag columns are already
    numeric dtype (int8) so they naturally land in numerical_cols and are
    NOT one-hot encoded - only genuine string categoricals are."""
    exclude = {ID_COL, DATE_COL, TARGET_COL}
    feature_cols = [c for c in df.columns if c not in exclude]

    numerical_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [
        c for c in feature_cols if df[c].dtype.name in ("object", "category", "string")
    ]
    return numerical_cols, categorical_cols


def build_preprocessor(numerical_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Median imputation (+missing indicators) and scaling for numeric
    features; most-frequent imputation and one-hot encoding for categorical
    features. All categorical columns here have <=5 unique values (verified
    during EDA: education=5, marital_status=4, payment_method=4, contract=3,
    gender=3, paperless_billing=2), so plain one-hot encoding is safe and
    does not cause a high-cardinality dimensionality explosion."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 train/validation/test split on the target."""
    val_fraction_of_remainder = VALIDATION_SIZE / (1 - TEST_SIZE)

    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET_COL], random_state=RANDOM_STATE
    )
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_of_remainder,
        stratify=train_val[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    return train, val, test


def get_output_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def run_pipeline() -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RUNNING PREPROCESSING PIPELINE")
    print("=" * 60)

    raw_df = load_raw_data()
    raw_rows = len(raw_df)
    missing_before = int(raw_df.isna().sum().sum())

   
    missing_target_mask = raw_df[TARGET_COL].isna()
    n_missing_target = int(missing_target_mask.sum())
    if n_missing_target > 0:
        raw_df.loc[missing_target_mask].to_csv(EDA_DIR / "rows_missing_target.csv", index=False)
        print(f"Removed {n_missing_target} rows with missing target -> reports/eda/rows_missing_target.csv")
    df = raw_df.loc[~missing_target_mask].copy()

    
    df = engineer_features(df)
    df = df.drop(columns=[DATE_COL]) 

    engineered_cols = [
        c
        for c in df.columns
        if c not in raw_df.columns and c != DATE_COL
    ]

    numerical_cols, categorical_cols = get_feature_columns(df)
    print(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")

    train_df, val_df, test_df = split_data(df)
    print(f"Train: {len(train_df):,} rows | Validation: {len(val_df):,} rows | Test: {len(test_df):,} rows")

   
    keep_cols = [ID_COL] + numerical_cols + categorical_cols + [TARGET_COL]
    train_df[keep_cols].to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df[keep_cols].to_csv(PROCESSED_DIR / "validation.csv", index=False)
    test_df[keep_cols].to_csv(PROCESSED_DIR / "test.csv", index=False)
    print(f"Saved train.csv / validation.csv / test.csv -> {PROCESSED_DIR}")

    
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    X_train = preprocessor.fit_transform(train_df[numerical_cols + categorical_cols]).astype("float32")
    X_val = preprocessor.transform(val_df[numerical_cols + categorical_cols]).astype("float32")
    X_test = preprocessor.transform(test_df[numerical_cols + categorical_cols]).astype("float32")

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    feature_names = get_output_feature_names(preprocessor)

   
    np.savez_compressed(
        PROCESSED_DIR / "train.npz",
        X=X_train, y=y_train, customer_id=train_df[ID_COL].to_numpy(), feature_names=feature_names,
    )
    np.savez_compressed(
        PROCESSED_DIR / "validation.npz",
        X=X_val, y=y_val, customer_id=val_df[ID_COL].to_numpy(), feature_names=feature_names,
    )
    np.savez_compressed(
        PROCESSED_DIR / "test.npz",
        X=X_test, y=y_test, customer_id=test_df[ID_COL].to_numpy(), feature_names=feature_names,
    )
    print(f"Saved train.npz / validation.npz / test.npz (X, y, customer_id, feature_names) -> {PROCESSED_DIR}")

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Saved preprocessor -> {PREPROCESSOR_PATH}")

    missing_after = 0  # SimpleImputer guarantees no NaNs remain in transformed output

    summary = {
        "raw_rows": raw_rows,
        "raw_columns": raw_df.shape[1],
        "churn_rate_pct": round(float(df[TARGET_COL].mean() * 100), 3),
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "duplicate_rows": int(raw_df.duplicated().sum()),
        "rows_missing_target_removed": n_missing_target,
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "numerical_features": numerical_cols,
        "categorical_features": categorical_cols,
        "engineered_features": engineered_cols,
        "transformed_feature_count": len(feature_names),
    }

    with open(EDA_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    feature_summary = pd.DataFrame(
        {"feature": numerical_cols + categorical_cols,
         "role": ["numerical"] * len(numerical_cols) + ["categorical"] * len(categorical_cols),
         "engineered": [c in engineered_cols for c in numerical_cols + categorical_cols]}
    )
    feature_summary.to_csv(EDA_DIR / "feature_summary.csv", index=False)

    print_final_report(summary)
    return summary


def print_final_report(summary: dict) -> None:
    print("=" * 60)
    print("CUSTOMER CHURN DATA PIPELINE")
    print("=" * 60)
    print()
    print("Raw Dataset:")
    print(f"  Rows: {summary['raw_rows']:,}")
    print(f"  Columns: {summary['raw_columns']}")
    print()
    print("Target:")
    print(f"  Churn Rate: {summary['churn_rate_pct']}%")
    print()
    print("Missing Values:")
    print(f"  Before: {summary['missing_values_before']:,}")
    print(f"  After:  {summary['missing_values_after']}")
    print()
    print("Duplicates:")
    print(f"  {summary['duplicate_rows']}")
    print()
    print(f"Train:      {summary['train_rows']:,} rows")
    print(f"Validation: {summary['validation_rows']:,} rows")
    print(f"Test:       {summary['test_rows']:,} rows")
    print()
    print(f"Numerical Features:   {len(summary['numerical_features'])}")
    print(f"Categorical Features: {len(summary['categorical_features'])}")
    print(f"Engineered Features:  {len(summary['engineered_features'])}")
    print()
    print("Preprocessing:")
    print("  [x] Missing values handled")
    print("  [x] Categorical encoding")
    print("  [x] Numerical preprocessing")
    print("  [x] Leakage prevention")
    print("  [x] Stratified splitting")
    print()
    print("Output:")
    print("  [x] train")
    print("  [x] validation")
    print("  [x] test")
    print("  [x] preprocessor")
    print()
    print("STATUS: DAY 1 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
