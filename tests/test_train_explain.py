import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from churn.data import normalize_features
from churn.explain import contributions, top_factors
from churn.features import build_pipeline
from churn.train import make_bundle, select_model


def test_select_model_prefers_simplest_within_one_std():
    cv = pd.DataFrame(
        {"cv_roc_auc_mean": [0.845, 0.847, 0.846], "cv_roc_auc_std": [0.01, 0.01, 0.01]},
        index=["Logistic Regression", "Random Forest", "XGBoost"],
    )
    assert select_model(cv) == "Logistic Regression"
    cv.loc["Logistic Regression", "cv_roc_auc_mean"] = 0.80
    assert select_model(cv) == "Random Forest"


@pytest.mark.parametrize(
    "model",
    [RandomForestClassifier(n_estimators=20, max_depth=4, random_state=0),
     XGBClassifier(n_estimators=30, max_depth=3)],
    ids=["random_forest", "xgboost"],
)
def test_tree_models_can_be_explained(customers, model):
    X, y = customers
    X = normalize_features(X)
    bundle = make_bundle(build_pipeline(model).fit(X, y), X, type(model).__name__, 0.5)
    shap_df, _ = contributions(bundle, X.head(10))
    assert shap_df.shape[0] == 10
    assert "Contract" in shap_df.columns
    factors = top_factors(bundle, X.head(2), k=3)
    assert len(factors) == 2 and len(factors[0]) == 3
