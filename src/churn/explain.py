"""Explain predictions with SHAP values, grouped back to business features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from churn.features import encoded_to_source

DISPLAY_NAMES = {
    "tenure": "Months as a customer",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "avg_monthly_spend": "Average monthly spend",
    "num_services": "Number of services",
    "tenure_group": "Customer age group",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Has a partner",
    "Dependents": "Has dependents",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}


def _encoded_contributions(bundle: dict, Xt: np.ndarray) -> np.ndarray:  # noqa: N803
    """SHAP values per encoded column, positive = pushes towards churn."""
    model = bundle["pipeline"].named_steps["model"]

    if isinstance(model, LogisticRegression):
        # For a linear model with independent features, SHAP = coef * (x - mean).
        return model.coef_[0] * (Xt - bundle["background_mean"])

    if type(model).__name__ == "XGBClassifier":
        import xgboost as xgb

        # XGBoost computes exact TreeSHAP values natively; the last column is the bias.
        contribs = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
        return contribs[:, :-1]

    if isinstance(model, RandomForestClassifier):
        import shap

        values = shap.TreeExplainer(model).shap_values(Xt, check_additivity=False)
        values = values[1] if isinstance(values, list) else values
        return values[..., 1] if values.ndim == 3 else values

    raise TypeError(f"No explainer for model type {type(model).__name__}")


def contributions(bundle: dict, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:  # noqa: N803
    """Return (SHAP per business feature, engineered feature values) for each row."""
    pipe = bundle["pipeline"]
    engineered = pipe.named_steps["engineer"].transform(X)
    preprocessor = pipe.named_steps["preprocess"]
    Xt = preprocessor.transform(engineered)  # noqa: N806
    encoded = _encoded_contributions(bundle, Xt)
    sources = encoded_to_source(preprocessor)
    grouped = pd.DataFrame(encoded, columns=sources, index=X.index).T.groupby(level=0).sum().T
    return grouped, engineered


def top_factors(bundle: dict, X: pd.DataFrame, k: int = 5) -> list[list[dict]]:  # noqa: N803
    """The k features that moved each customer's score the most."""
    shap_df, engineered = contributions(bundle, X)
    results = []
    for idx, row in shap_df.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index)[:k]
        factors = []
        for feature, impact in top.items():
            value = engineered.at[idx, feature]
            if isinstance(value, (float, np.floating)):
                value = round(float(value), 2)
            elif isinstance(value, np.integer):
                value = int(value)
            factors.append(
                {
                    "feature": feature,
                    "label": DISPLAY_NAMES.get(feature, feature),
                    "value": value,
                    "impact": round(float(impact), 4),
                    "direction": "raises risk" if impact > 0 else "lowers risk",
                }
            )
        results.append(factors)
    return results


def global_importance(bundle: dict, X: pd.DataFrame) -> pd.Series:  # noqa: N803
    """Mean absolute SHAP value per business feature, largest first."""
    shap_df, _ = contributions(bundle, X)
    return shap_df.abs().mean().sort_values(ascending=False)
