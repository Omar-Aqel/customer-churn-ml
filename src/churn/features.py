"""Feature engineering and the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn import config

ENGINEERED_NUMERIC = ["avg_monthly_spend", "num_services"]
ENGINEERED_CATEGORICAL = ["tenure_group"]

TENURE_BINS = [-1, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49m+"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add business features derived from the raw columns.

    - avg_monthly_spend: what the customer really paid per month so far
    - num_services: how many optional services they pay for (more = more locked in)
    - tenure_group: customer age bucket; churn is highest in the first year
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 - sklearn naming
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        out = X.copy()
        tenure = out["tenure"].astype(float)
        out["avg_monthly_spend"] = np.where(
            tenure > 0, out["TotalCharges"] / tenure.clip(lower=1), out["MonthlyCharges"]
        )
        out["num_services"] = (out[config.SERVICE_COLUMNS] == "Yes").sum(axis=1)
        if "InternetService" in out:
            out["num_services"] += (out["InternetService"] != "No").astype(int)
        out["tenure_group"] = pd.cut(
            tenure, bins=TENURE_BINS, labels=TENURE_LABELS
        ).astype(str)
        return out

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else config.INPUT_FEATURES
        return np.array(base + ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL)


def numeric_columns() -> list[str]:
    return config.NUMERIC_FEATURES + ENGINEERED_NUMERIC


def categorical_columns() -> list[str]:
    return config.CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical ones."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_columns()),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns(),
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model) -> Pipeline:
    """Full pipeline: raw customer record -> engineered features -> encoded matrix -> model."""
    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer()),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def encoded_to_source(preprocessor: ColumnTransformer) -> list[str]:
    """For each encoded column, the original feature it came from.

    One-hot encoding splits "Contract" into three columns; this maps them back so
    explanations can be shown per business feature.
    """
    sources: list[str] = list(preprocessor.named_transformers_["num"].feature_names_in_)
    encoder: OneHotEncoder = preprocessor.named_transformers_["cat"]
    for col, cats in zip(encoder.feature_names_in_, encoder.categories_, strict=True):
        sources.extend([col] * len(cats))
    return sources
