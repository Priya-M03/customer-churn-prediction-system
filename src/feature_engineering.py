
import numpy as np
import pandas as pd

from src.config import DATE_COL


ENGINEERED_FEATURES = {
    "signup_year": ("year(signup_date)", "Cohort/vintage effects on churn."),
    "signup_month": ("month(signup_date)", "Seasonality of signups."),
    "signup_quarter": ("quarter(signup_date)", "Coarser seasonality than month, less sparse per bucket."),
    "avg_monthly_spend": (
        "totalcharges / tenure",
        "Normalizes cumulative spend by tenure so customers of different ages are comparable; "
        "raw totalcharges is dominated by tenure length.",
    ),
    "complaint_per_month": (
        "num_complaints / tenure",
        "Complaint rate rather than raw count so short- and long-tenure customers are comparable.",
    ),
    "service_calls_per_month": (
        "num_service_calls / tenure",
        "Same normalization logic as complaint_per_month, applied to service calls.",
    ),
    "late_payment_ratio": (
        "late_payments / tenure",
        "Rate of late payments relative to how many billing cycles the customer has had.",
    ),
    "interaction_recency": (
        "days_since_last_interaction / (tenure * 30 + 1)",
        "How recent the last interaction is relative to the customer's overall relationship "
        "length — a raw day count means something different for a 1-month vs 5-year customer.",
    ),
}


def process_date_column(df: pd.DataFrame, date_col: str = DATE_COL) -> pd.DataFrame:
    """Decompose signup_date into signup_year/month/quarter. The raw datetime
    is kept (not dropped) so downstream code can choose to exclude it, but it
    is never fed to the ML pipeline as a raw string/datetime feature."""
    if date_col not in df.columns:
        return df

    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out[date_col]):
        out[date_col] = pd.to_datetime(out[date_col])

    out["signup_year"] = out[date_col].dt.year.astype("int16")
    out["signup_month"] = out[date_col].dt.month.astype("int8")
    out["signup_quarter"] = out[date_col].dt.quarter.astype("int8")
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add churn-relevant engineered features, each only if its source
    columns exist. Divisions guard against zero-tenure customers (tenure=1
    is the minimum observed, but we guard defensively regardless)."""
    out = process_date_column(df)

    safe_tenure = out["tenure"].replace(0, np.nan) if "tenure" in out.columns else None

    if {"totalcharges", "tenure"}.issubset(out.columns):
        out["avg_monthly_spend"] = (out["totalcharges"] / safe_tenure).astype("float32")

    if {"num_complaints", "tenure"}.issubset(out.columns):
        out["complaint_per_month"] = (out["num_complaints"] / safe_tenure).astype("float32")

    if {"num_service_calls", "tenure"}.issubset(out.columns):
        out["service_calls_per_month"] = (out["num_service_calls"] / safe_tenure).astype("float32")

    if {"late_payments", "tenure"}.issubset(out.columns):
        out["late_payment_ratio"] = (out["late_payments"] / safe_tenure).astype("float32")

    if {"days_since_last_interaction", "tenure"}.issubset(out.columns):
        out["interaction_recency"] = (
            out["days_since_last_interaction"] / (out["tenure"] * 30 + 1)
        ).astype("float32")

    return out


if __name__ == "__main__":
    from src.data_loader import load_raw_data

    data = load_raw_data()
    engineered = engineer_features(data)
    new_cols = [c for c in engineered.columns if c not in data.columns]
    print("Engineered features:", new_cols)
    print(engineered[new_cols].describe())
