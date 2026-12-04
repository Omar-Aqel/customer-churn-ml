"""Download, load and clean the Telco Customer Churn dataset."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import pandas as pd

from churn import config

log = logging.getLogger(__name__)


def download_data(path: Path = config.RAW_DATA_PATH, force: bool = False) -> Path:
    """Download the public IBM Telco churn CSV if it is not already on disk."""
    if path.exists() and not force:
        log.info("Dataset already at %s", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading dataset from %s", config.DATA_URL)
    urllib.request.urlretrieve(config.DATA_URL, path)  # noqa: S310 - fixed https URL
    return path


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Make raw customer records consistent so the model sees one format.

    Used both for training data and for new records at prediction time.
    """
    out = df.copy()

    # TotalCharges is stored as text and is blank for brand-new customers (tenure 0).
    if "TotalCharges" in out:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce").fillna(0.0)
    for col in ("tenure", "MonthlyCharges"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # SeniorCitizen comes as 0/1 while every other yes/no column uses text.
    if "SeniorCitizen" in out:
        out["SeniorCitizen"] = (
            out["SeniorCitizen"].astype(str).str.strip().replace({"1": "Yes", "0": "No"})
        )

    for col in config.CATEGORICAL_FEATURES:
        if col in out:
            out[col] = out[col].astype(str).str.strip()
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataset and encode the target as 0/1."""
    out = normalize_features(df)
    if config.TARGET in out:
        out[config.TARGET] = (out[config.TARGET].astype(str).str.strip() == "Yes").astype(int)
    missing = out[config.NUMERIC_FEATURES].isna().sum().sum()
    if missing:
        log.warning("Dropping %d rows with missing numeric values", missing)
        out = out.dropna(subset=config.NUMERIC_FEATURES)
    return out.reset_index(drop=True)


def load_dataset(path: Path = config.RAW_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and target y, downloading the data first if needed."""
    download_data(path)
    df = clean(pd.read_csv(path))
    return df[config.INPUT_FEATURES], df[config.TARGET]


def validate_columns(df: pd.DataFrame) -> list[str]:
    """Return the required input columns missing from df."""
    return [c for c in config.INPUT_FEATURES if c not in df.columns]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = download_data()
    X, y = load_dataset(p)
    print(f"{len(X):,} customers, {X.shape[1]} features, churn rate {y.mean():.1%}")
