"""Step 1: check the raw data, remove unusable columns and save a clean copy."""
import pandas as pd

from config import CLEAN_FILE, RAW_FILE, TARGET

# The first three only identify a customer. Complain appears in some versions
# of this dataset and nearly gives away the answer (data leakage).
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Complain"]


def check_quality(df):
    """Return the main data quality figures."""
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing values": int(df.isna().sum().sum()),
        "duplicate rows": int(df.duplicated().sum()),
        "duplicate customers": int(df["CustomerId"].duplicated().sum()),
        "ages outside 18-100": int((~df["Age"].between(18, 100)).sum()),
        "negative balances": int((df["Balance"] < 0).sum()),
        "zero balances (%)": round((df["Balance"] == 0).mean() * 100, 2),
        "churn rate (%)": round(df[TARGET].mean() * 100, 2),
    }


def clean(df):
    """Remove identifier and leakage columns if they are present."""
    return df.drop(columns=DROP_COLUMNS, errors="ignore")


def main():
    if not RAW_FILE.exists():
        raise SystemExit(f"Dataset not found. Download it to {RAW_FILE} (see README).")
    raw = pd.read_csv(RAW_FILE)
    for name, value in check_quality(raw).items():
        print(f"{name:22} {value}")
    cleaned = clean(raw)
    cleaned.to_csv(CLEAN_FILE, index=False)
    print(f"Saved {CLEAN_FILE.name}: {cleaned.shape[0]} rows, {cleaned.shape[1]} columns")


if __name__ == "__main__":
    main()
