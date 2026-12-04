import numpy as np
import pandas as pd

from churn import config
from churn.data import clean, normalize_features, validate_columns
from churn.features import FeatureEngineer, build_preprocessor, encoded_to_source


def test_clean_handles_blank_total_charges_and_target():
    raw = pd.DataFrame(
        {
            **{c: ["No", "Yes"] for c in config.CATEGORICAL_FEATURES},
            "SeniorCitizen": [0, 1],
            "tenure": [0, 10],
            "MonthlyCharges": [20.0, 50.0],
            "TotalCharges": [" ", "500.5"],
            "Churn": ["No", "Yes"],
        }
    )
    out = clean(raw)
    assert out["TotalCharges"].tolist() == [0.0, 500.5]
    assert out["Churn"].tolist() == [0, 1]
    assert out["SeniorCitizen"].tolist() == ["No", "Yes"]


def test_validate_columns_reports_missing(customers):
    X, _ = customers
    assert validate_columns(X) == []
    assert validate_columns(X.drop(columns=["Contract"])) == ["Contract"]


def test_feature_engineer_adds_columns_without_dividing_by_zero(customers):
    X = normalize_features(customers[0])
    out = FeatureEngineer().fit_transform(X)
    for col in ("avg_monthly_spend", "num_services", "tenure_group"):
        assert col in out
    assert np.isfinite(out["avg_monthly_spend"]).all()
    new = out[X["tenure"] == 0]
    assert (new["avg_monthly_spend"] == new["MonthlyCharges"]).all()
    assert out["num_services"].between(0, 9).all()


def test_encoded_columns_map_back_to_source_features(customers):
    X = FeatureEngineer().transform(normalize_features(customers[0]))
    pre = build_preprocessor().fit(X)
    sources = encoded_to_source(pre)
    assert len(sources) == pre.transform(X).shape[1]
    assert set(sources) >= set(config.INPUT_FEATURES)
