
import numpy as np
import pandas as pd
import pytest

from src.config import DATE_COL, ID_COL, RANDOM_STATE, TARGET_COL
from src.data_loader import find_raw_csv
from src.feature_engineering import engineer_features
from src.preprocessing import build_preprocessor, get_feature_columns, split_data


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(RANDOM_STATE)
    n = 500
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST{i:06d}" for i in range(n)],
            "signup_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D"),
            "age": rng.integers(18, 90, n),
            "gender": rng.choice(["Male", "Female", "Other"], n),
            "contract": rng.choice(["month_to_month", "one_year", "two_year"], n),
            "payment_method": rng.choice(["credit_card", "bank_transfer"], n),
            "paperless_billing": rng.choice(["Yes", "No"], n),
            "tenure": rng.integers(1, 72, n),
            "monthlycharges": rng.uniform(20, 150, n),
            "totalcharges": rng.uniform(16, 8000, n),
            "num_complaints": rng.integers(0, 5, n).astype(float),
            "num_service_calls": rng.integers(0, 10, n),
            "late_payments": rng.integers(0, 5, n),
            "days_since_last_interaction": rng.integers(1, 365, n),
            "churn": rng.integers(0, 2, n),
        }
    )
    # Sprinkle some missing values, like the real dataset.
    df.loc[df.sample(frac=0.05, random_state=RANDOM_STATE).index, "num_complaints"] = np.nan
    return df


def test_raw_csv_is_detected():
    path = find_raw_csv()
    assert path.endswith(".csv")


def test_target_exists_and_has_no_missing(sample_df):
    assert TARGET_COL in sample_df.columns
    assert sample_df[TARGET_COL].isna().sum() == 0


def test_no_duplicate_customer_ids(sample_df):
    assert sample_df[ID_COL].duplicated().sum() == 0


def test_feature_engineering_adds_expected_columns(sample_df):
    engineered = engineer_features(sample_df)
    for col in ["signup_year", "signup_month", "signup_quarter", "avg_monthly_spend", "complaint_per_month"]:
        assert col in engineered.columns
    # row-wise only: same row count, original columns untouched
    assert len(engineered) == len(sample_df)
    np.testing.assert_allclose(
        engineered["avg_monthly_spend"].astype("float64"),
        sample_df["totalcharges"] / sample_df["tenure"],
        rtol=1e-5,
    )


def test_no_target_leakage_in_engineered_features(sample_df):
    engineered = engineer_features(sample_df)
    new_cols = [c for c in engineered.columns if c not in sample_df.columns]
    assert TARGET_COL not in new_cols
    for col in new_cols:
        assert TARGET_COL not in col


def test_train_val_test_split_is_disjoint_and_stratified(sample_df):
    engineered = engineer_features(sample_df).drop(columns=[DATE_COL])
    train, val, test = split_data(engineered)

    train_ids = set(train[ID_COL])
    val_ids = set(val[ID_COL])
    test_ids = set(test[ID_COL])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train) + len(val) + len(test) == len(engineered)

    overall_rate = engineered[TARGET_COL].mean()
    for split in (train, val, test):
        assert abs(split[TARGET_COL].mean() - overall_rate) < 0.15  # loose bound, small sample


def test_preprocessor_fits_on_train_only_and_transforms_consistently(sample_df):
    engineered = engineer_features(sample_df).drop(columns=[DATE_COL])
    train, val, test = split_data(engineered)
    numerical_cols, categorical_cols = get_feature_columns(engineered)

    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    X_train = preprocessor.fit_transform(train[numerical_cols + categorical_cols])
    X_val = preprocessor.transform(val[numerical_cols + categorical_cols])
    X_test = preprocessor.transform(test[numerical_cols + categorical_cols])

    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1]
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()
    assert not np.isnan(X_test).any()

    # Refitting on the same training data must be deterministic.
    preprocessor2 = build_preprocessor(numerical_cols, categorical_cols)
    X_train2 = preprocessor2.fit_transform(train[numerical_cols + categorical_cols])
    np.testing.assert_allclose(X_train, X_train2)


def test_customer_id_and_target_excluded_from_features(sample_df):
    engineered = engineer_features(sample_df).drop(columns=[DATE_COL])
    numerical_cols, categorical_cols = get_feature_columns(engineered)
    all_feature_cols = numerical_cols + categorical_cols
    assert ID_COL not in all_feature_cols
    assert TARGET_COL not in all_feature_cols
