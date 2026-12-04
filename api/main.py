"""REST API for churn predictions.

Run:  uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from churn import __version__
from churn.predict import ModelNotFoundError, load_bundle, predict_frame, predict_one
from churn.schemas import BatchRequest, BatchResponse, Customer, ExplainedPrediction, Health

app = FastAPI(
    title="Customer Churn Prediction API",
    version=__version__,
    description="Scores telecom customers by how likely they are to cancel, and explains why.",
)


def get_bundle() -> dict:
    try:
        return load_bundle()
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


Bundle = Annotated[dict, Depends(get_bundle)]


@app.get("/health", response_model=Health, tags=["service"])
def health(bundle: Bundle) -> Health:
    return Health(
        status="ok",
        model=bundle["model_name"],
        threshold=round(bundle["threshold"], 3),
        trained_at=bundle["trained_at"],
    )


@app.get("/model/metrics", tags=["service"])
def model_metrics(bundle: Bundle) -> dict:
    """Evaluation results saved at training time."""
    return bundle["metrics"]


@app.post("/predict", response_model=ExplainedPrediction, tags=["predictions"])
def predict(customer: Customer, bundle: Bundle) -> dict:
    """Score one customer and return the five factors that moved the score most."""
    return predict_one(customer.model_dump(), bundle=bundle)


@app.post("/predict/batch", response_model=BatchResponse, tags=["predictions"])
def predict_batch(request: BatchRequest, bundle: Bundle) -> dict:
    """Score up to 5,000 customers in one call (no explanations, for speed)."""
    scored = predict_frame([c.model_dump() for c in request.customers], bundle=bundle)
    return {
        "count": len(scored),
        "predicted_churners": int(scored["will_churn"].sum()),
        "predictions": scored.to_dict(orient="records"),
    }
