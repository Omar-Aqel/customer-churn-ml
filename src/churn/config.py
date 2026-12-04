"""Project-wide settings: paths, column names and constants."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("CHURN_ROOT", Path(__file__).resolve().parents[2]))

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_DATA_PATH = ROOT / "data" / "raw" / "telco_churn.csv"
SAMPLE_DATA_PATH = ROOT / "data" / "sample" / "customers_sample.csv"

MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", ROOT / "models" / "churn_model.joblib"))
REPORTS_DIR = ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.json"
IMAGES_DIR = ROOT / "docs" / "images"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

ID_COL = "customerID"
TARGET = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# The raw columns a customer record must have to be scored.
INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Optional add-on services, used to count how many a customer pays for.
SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Risk bands shown to people. The yes/no decision uses the tuned threshold instead.
RISK_BANDS = [(0.6, "high"), (0.3, "medium"), (0.0, "low")]
