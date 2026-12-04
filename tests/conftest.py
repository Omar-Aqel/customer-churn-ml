"""Shared fixtures. Tests build a small model on synthetic data, so they need no download."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn.features import build_pipeline
from churn.train import make_bundle

YES_NO = ["Yes", "No"]
INTERNET_ADDON = ["Yes", "No", "No internet service"]


def make_customers(n: int = 300, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    monthly = rng.uniform(18, 118, n).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    df = pd.DataFrame(
        {
            "gender": rng.choice(["Female", "Male"], n),
            "SeniorCitizen": rng.choice([0, 1], n),
            "Partner": rng.choice(YES_NO, n),
            "Dependents": rng.choice(YES_NO, n),
            "tenure": tenure,
            "PhoneService": rng.choice(YES_NO, n),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": rng.choice(INTERNET_ADDON, n),
            "OnlineBackup": rng.choice(INTERNET_ADDON, n),
            "DeviceProtection": rng.choice(INTERNET_ADDON, n),
            "TechSupport": rng.choice(INTERNET_ADDON, n),
            "StreamingTV": rng.choice(INTERNET_ADDON, n),
            "StreamingMovies": rng.choice(INTERNET_ADDON, n),
            "Contract": contract,
            "PaperlessBilling": rng.choice(YES_NO, n),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": (monthly * tenure).round(2).astype(str),
        }
    )
    # Churn is more likely for short tenure and monthly contracts, like the real data.
    logit = 1.2 - 0.06 * tenure + 1.5 * (contract == "Month-to-month") + 0.01 * monthly
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit + 2))).astype(int), name="Churn")
    return df, y


@pytest.fixture(scope="session")
def customers():
    return make_customers()


@pytest.fixture(scope="session")
def bundle(customers):
    from churn.data import normalize_features

    X, y = customers
    X = normalize_features(X)
    pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    pipe.fit(X, y)
    return make_bundle(pipe, X, "Logistic Regression", threshold=0.4, metrics={"best_model": "test"})


@pytest.fixture
def example_customer() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.7,
        "TotalCharges": 287.1,
    }
