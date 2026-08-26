

import glob
import logging
import os

import pandas as pd

from src.config import RAW_DIR

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


_DTYPE_MAP = {
    "customer_id": "string",
    "gender": "category",
    "education": "category",
    "marital_status": "category",
    "contract": "category",
    "payment_method": "category",
    "paperless_billing": "category",
    "age": "int16",
    "annual_income": "float32",
    "dependents": "int8",
    "tenure": "int16",
    "senior_citizen": "int8",
    "monthlycharges": "float32",
    "totalcharges": "float32",
    "num_services": "int8",
    "has_phone_service": "int8",
    "has_internet_service": "int8",
    "has_online_security": "int8",
    "has_online_backup": "int8",
    "has_device_protection": "int8",
    "has_tech_support": "int8",
    "has_streaming_tv": "int8",
    "has_streaming_movies": "int8",
    "customer_satisfaction": "float32",
    "num_complaints": "float32",
    "num_service_calls": "int16",
    "late_payments": "int16",
    "avg_monthly_gb": "float32",
    "days_since_last_interaction": "int32",
    "credit_score": "float32",
    "churn": "int8",
}


def find_raw_csv(raw_dir=RAW_DIR) -> str:
    """Detect the raw dataset CSV in data/raw rather than assuming a filename."""
    candidates = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found in {raw_dir}. Download the Kaggle dataset into this folder first."
        )
    if len(candidates) > 1:
        logger.warning(
            "Multiple CSV files found in %s, using the first one: %s", raw_dir, candidates[0]
        )
    return candidates[0]


def load_raw_data(path: str | None = None, parse_dates: bool = True) -> pd.DataFrame:
    """Load the full raw dataset. Never silently drops rows."""
    csv_path = path or find_raw_csv()
    logger.info("Loading dataset from: %s", csv_path)

    dtypes = {k: v for k, v in _DTYPE_MAP.items() if k != "signup_date"}
    parse_dates_arg = ["signup_date"] if parse_dates else None

    df = pd.read_csv(csv_path, dtype=dtypes, parse_dates=parse_dates_arg)

    logger.info("Loaded dataframe with shape: %s", df.shape)
    return df


def print_dataset_overview(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print()
    print("Column names:")
    for col in df.columns:
        print(f"  - {col}")
    print()
    print("Data types:")
    print(df.dtypes)
    print()
    mem_bytes = df.memory_usage(deep=True).sum()
    print(f"Memory usage: {mem_bytes / 1024 ** 2:.2f} MB")
    print("=" * 60)


if __name__ == "__main__":
    data = load_raw_data()
    print_dataset_overview(data)
