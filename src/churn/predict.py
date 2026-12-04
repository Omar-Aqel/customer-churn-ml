"""Score customers with the saved model. Shared by the API and the Streamlit app."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from churn import config
from churn.data import normalize_features, validate_columns
from churn.explain import top_factors


class ModelNotFoundError(FileNotFoundError):
    pass


@lru_cache(maxsize=2)
def load_bundle(path: str | Path = config.MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(f"No model at {path}. Train one first: python -m churn.train")
    return joblib.load(path)


def risk_level(probability: float) -> str:
    for cutoff, label in config.RISK_BANDS:
        if probability >= cutoff:
            return label
    return "low"


def _prepare(records: pd.DataFrame | list[dict] | dict) -> pd.DataFrame:
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records
    missing = validate_columns(df)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return normalize_features(df[config.INPUT_FEATURES]).reset_index(drop=True)


def predict_frame(records, bundle: dict | None = None) -> pd.DataFrame:
    """Score many customers. Returns probability, yes/no decision and risk band per row."""
    bundle = bundle or load_bundle()
    X = _prepare(records)  # noqa: N806
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "churn_probability": proba.round(4),
            "will_churn": proba >= bundle["threshold"],
            "risk_level": [risk_level(p) for p in proba],
        }
    )


# Actions a retention team can take when a factor pushes risk up.
_RETENTION_PLAYBOOK = {
    "Contract": (lambda v: v == "Month-to-month",
                 "Offer a discount for moving to a one- or two-year contract."),
    "tenure": (lambda v: v <= 12,
               "New customer: schedule an onboarding check-in call in the first months."),
    "tenure_group": (lambda v: v == "0-12m",
                     "New customer: schedule an onboarding check-in call in the first months."),
    "InternetService": (lambda v: v == "Fiber optic",
                        "Review fiber plan pricing and service quality for this customer."),
    "PaymentMethod": (lambda v: v == "Electronic check",
                      "Encourage automatic card or bank payment, which correlates with loyalty."),
    "OnlineSecurity": (lambda v: v == "No", "Offer a free trial of the online security add-on."),
    "TechSupport": (lambda v: v == "No", "Offer a free month of tech support."),
    "MonthlyCharges": (lambda v: v >= 70, "Check whether a cheaper bundle fits their usage."),
    "avg_monthly_spend": (lambda v: v >= 70, "Check whether a cheaper bundle fits their usage."),
    "PaperlessBilling": (lambda v: v == "Yes", "Send a clear monthly bill summary by email."),
}


def recommendations(factors: list[dict], limit: int = 3) -> list[str]:
    tips: list[str] = []
    for f in factors:
        rule = _RETENTION_PLAYBOOK.get(f["feature"])
        if f["impact"] > 0 and rule:
            try:
                applies = rule[0](f["value"])
            except TypeError:
                applies = False
            if applies and rule[1] not in tips:
                tips.append(rule[1])
    return tips[:limit]


def predict_one(record: dict, bundle: dict | None = None, explain: bool = True) -> dict:
    """Score one customer, with the top reasons and suggested retention actions."""
    bundle = bundle or load_bundle()
    X = _prepare(record)  # noqa: N806
    proba = float(bundle["pipeline"].predict_proba(X)[0, 1])
    result = {
        "churn_probability": round(proba, 4),
        "will_churn": proba >= bundle["threshold"],
        "risk_level": risk_level(proba),
        "threshold": round(bundle["threshold"], 3),
        "model": bundle["model_name"],
    }
    if explain:
        factors = top_factors(bundle, X, k=5)[0]
        result["top_factors"] = factors
        result["recommendations"] = recommendations(factors)
    return result
