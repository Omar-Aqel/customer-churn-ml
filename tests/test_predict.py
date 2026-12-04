import pytest

from churn import config
from churn.evaluate import best_threshold, classification_metrics
from churn.predict import predict_frame, predict_one, recommendations, risk_level


def test_predict_frame_returns_one_row_per_customer(bundle, customers):
    X, _ = customers
    out = predict_frame(X.head(25), bundle=bundle)
    assert len(out) == 25
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["risk_level"]) <= {"low", "medium", "high"}
    assert (out["will_churn"] == (out["churn_probability"] >= bundle["threshold"])).all()


def test_predict_frame_rejects_missing_columns(bundle, customers):
    X, _ = customers
    with pytest.raises(ValueError, match="Contract"):
        predict_frame(X.drop(columns=["Contract"]).head(3), bundle=bundle)


def test_predict_one_explains_the_score(bundle, example_customer):
    res = predict_one(example_customer, bundle=bundle)
    assert 0 <= res["churn_probability"] <= 1
    assert len(res["top_factors"]) == 5
    labels = {f["feature"] for f in res["top_factors"]}
    assert labels <= set(config.INPUT_FEATURES) | {"avg_monthly_spend", "num_services", "tenure_group"}


def test_risky_customer_scores_higher_than_loyal_one(bundle, example_customer):
    loyal = {**example_customer, "tenure": 70, "Contract": "Two year", "TotalCharges": 6700.0}
    assert predict_one(example_customer, bundle)["churn_probability"] > predict_one(loyal, bundle)[
        "churn_probability"
    ]


@pytest.mark.parametrize(("p", "band"), [(0.05, "low"), (0.3, "medium"), (0.59, "medium"), (0.9, "high")])
def test_risk_bands(p, band):
    assert risk_level(p) == band


def test_recommendations_only_for_factors_that_raise_risk():
    factors = [
        {"feature": "Contract", "value": "Month-to-month", "impact": 0.8},
        {"feature": "TechSupport", "value": "No", "impact": -0.2},
    ]
    tips = recommendations(factors)
    assert len(tips) == 1 and "contract" in tips[0]


def test_threshold_and_metrics():
    y = [0, 0, 0, 1, 1]
    p = [0.1, 0.2, 0.35, 0.4, 0.9]
    t = best_threshold(y, __import__("numpy").array(p))
    assert 0.2 < t <= 0.4
    m = classification_metrics(y, p, t)
    assert m["recall"] == 1.0 and m["roc_auc"] == 1.0
