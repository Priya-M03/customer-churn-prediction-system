
import json

import pandas as pd

from src.config import DATE_COL, EDA_DIR, ID_COL, TARGET_COL

BINARY_FLAG_COLS = [
    "senior_citizen",
    "has_phone_service",
    "has_internet_service",
    "has_online_security",
    "has_online_backup",
    "has_device_protection",
    "has_tech_support",
    "has_streaming_tv",
    "has_streaming_movies",
]


def check_shape(df: pd.DataFrame) -> tuple[int, int]:
    return df.shape


def check_duplicate_rows(df: pd.DataFrame) -> int:
    return int(df.duplicated().sum())


def check_duplicate_ids(df: pd.DataFrame, id_col: str = ID_COL) -> int:
    if id_col not in df.columns:
        return 0
    return int(df[id_col].duplicated().sum())


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df)) * 100
    report = pd.DataFrame(
        {
            "column": missing_count.index,
            "missing_count": missing_count.values,
            "missing_percentage": missing_pct.values.round(3),
        }
    )
    report = report.sort_values("missing_percentage", ascending=False).reset_index(drop=True)
    return report


def categorize_columns(df: pd.DataFrame) -> dict:
    identifier_cols = [c for c in [ID_COL] if c in df.columns]
    date_cols = [c for c in [DATE_COL] if c in df.columns]
    target_cols = [c for c in [TARGET_COL] if c in df.columns]

    categorical_cols = [
        c
        for c in df.columns
        if (df[c].dtype.name in ("object", "category", "string") or c in BINARY_FLAG_COLS)
        and c not in identifier_cols + date_cols + target_cols
    ]
    numerical_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and c not in identifier_cols + date_cols + target_cols + categorical_cols
    ]

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols,
        "date": date_cols,
        "identifier": identifier_cols,
        "target": target_cols,
    }


def unique_value_report(df: pd.DataFrame, categorical_cols: list[str], top_n: int = 5) -> pd.DataFrame:
    rows = []
    for col in categorical_cols:
        vc = df[col].value_counts(dropna=False)
        rows.append(
            {
                "column": col,
                "number_of_unique_values": int(df[col].nunique(dropna=False)),
                "top_values": vc.head(top_n).to_dict(),
            }
        )
    return pd.DataFrame(rows)


def numerical_statistics(df: pd.DataFrame, numerical_cols: list[str]) -> pd.DataFrame:
    return df[numerical_cols].describe().T


def target_analysis(df: pd.DataFrame, target_col: str = TARGET_COL) -> dict:
    missing_target = int(df[target_col].isna().sum())
    counts = df[target_col].value_counts(dropna=True)
    pct = (counts / counts.sum() * 100).round(3)
    minority_pct = float(pct.min())
    return {
        "value_counts": counts.to_dict(),
        "percentage_distribution": pct.to_dict(),
        "missing_target_values": missing_target,
        "is_imbalanced": minority_pct < 20.0,  # rule of thumb threshold, documented in report
        "minority_class_percentage": minority_pct,
    }


def run_full_validation(df: pd.DataFrame, save_reports: bool = True) -> dict:
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    shape = check_shape(df)
    print(f"Shape: {shape[0]:,} rows x {shape[1]} columns")

    dup_rows = check_duplicate_rows(df)
    print(f"Duplicate rows: {dup_rows}")

    dup_ids = check_duplicate_ids(df)
    print(f"Duplicate customer IDs: {dup_ids}")

    missing_df = missing_value_report(df)
    print("\nMissing values (top 10 by percentage):")
    print(missing_df.head(10).to_string(index=False))

    col_types = categorize_columns(df)
    print("\nColumn categorization:")
    for k, v in col_types.items():
        print(f"  {k}: {len(v)} columns -> {v}")

    unique_df = unique_value_report(df, col_types["categorical"])
    print("\nUnique value report (categorical columns):")
    print(unique_df.to_string(index=False))

    numeric_stats = numerical_statistics(df, col_types["numerical"])
    print("\nNumerical statistics:")
    print(numeric_stats)

    target_info = target_analysis(df)
    print("\nTarget analysis:")
    print(json.dumps(target_info, indent=2, default=str))

    if save_reports:
        EDA_DIR.mkdir(parents=True, exist_ok=True)
        missing_df.to_csv(EDA_DIR / "missing_values.csv", index=False)
        unique_df.to_csv(EDA_DIR / "unique_values.csv", index=False)
        numeric_stats.to_csv(EDA_DIR / "numerical_statistics.csv")
        with open(EDA_DIR / "target_analysis.json", "w") as f:
            json.dump(target_info, f, indent=2, default=str)
        print(f"\nReports saved to: {EDA_DIR}")

    print("=" * 60)

    return {
        "shape": shape,
        "duplicate_rows": dup_rows,
        "duplicate_ids": dup_ids,
        "missing_values": missing_df,
        "column_types": col_types,
        "unique_values": unique_df,
        "numerical_statistics": numeric_stats,
        "target_analysis": target_info,
    }


if __name__ == "__main__":
    from src.data_loader import load_raw_data

    data = load_raw_data()
    run_full_validation(data)
