"""Shared paths, column names and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "Churn_Modelling.csv"
CLEAN_FILE = ROOT / "data" / "churn_clean.csv"
SQL_DIR = ROOT / "sql"
MODEL_FILE = ROOT / "models" / "churn_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "Exited"
CATEGORICAL = ["Geography", "Gender"]
NUMERIC = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
FEATURES = CATEGORICAL + NUMERIC
# Gender did not improve cross-validated results, so the model does not use it.
# It stays in the data so the fairness check can compare groups.
MODEL_FEATURES = [f for f in FEATURES if f != "Gender"]

SEED = 42
TEST_SIZE = 0.2
# Only use the tuned model if it beats the simpler one by at least this much.
MIN_TUNING_GAIN = 0.005
CONTACT_SHARES = [0.05, 0.10, 0.20, 0.30]

# Campaign assumptions. The dataset has no cost data, so these are examples to
# replace with real figures, not findings.
CONTACT_COST = 20      # euros to contact one customer
SAVE_RATE = 0.20       # share of contacted churners who decide to stay
CUSTOMER_VALUE = 500   # euros gained by keeping one customer
