"""Central configuration for the churn data pipeline. All scripts import from here
so that paths, seeds, and split ratios stay consistent across the project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"

REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_DIR = REPORTS_DIR / "eda"

MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"


RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15  # fraction of the FULL dataset (not of the remainder)


TARGET_COL = "churn"
ID_COL = "customer_id"
DATE_COL = "signup_date"


VIZ_SAMPLE_SIZE = 100_000

SANITY_BOUNDS = {
    "age": (0, 100),
    "annual_income": (0, None),
    "monthlycharges": (0, None),
    "totalcharges": (0, None),
    "tenure": (0, None),
    "customer_satisfaction": (1, 9),  # observed scale in this dataset is 1-9, not the typical 1-5
    "num_complaints": (0, None),
    "num_service_calls": (0, None),
    "late_payments": (0, None),
    "avg_monthly_gb": (0, None),
    "credit_score": (300, 850),
    "days_since_last_interaction": (0, None),
}
