import pytest
from fastapi.testclient import TestClient

from api.main import app, get_bundle


@pytest.fixture
def client(bundle):
    app.dependency_overrides[get_bundle] = lambda: bundle
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability_and_factors(client, example_customer):
    r = client.post("/predict", json=example_customer)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert len(body["top_factors"]) == 5


def test_predict_validates_input(client, example_customer):
    bad = {**example_customer, "Contract": "Weekly", "tenure": -1}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    fields = {e["loc"][-1] for e in r.json()["detail"]}
    assert {"Contract", "tenure"} <= fields


def test_batch(client, example_customer):
    loyal = {**example_customer, "tenure": 70, "Contract": "Two year", "TotalCharges": 6700.0}
    r = client.post("/predict/batch", json={"customers": [example_customer, loyal]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_missing_model_returns_503(example_customer, tmp_path, monkeypatch):
    from churn import predict

    def no_model():
        raise predict.ModelNotFoundError("no model")

    monkeypatch.setattr("api.main.load_bundle", no_model)
    r = TestClient(app).get("/health")
    assert r.status_code == 503
