# Customer Churn Prediction

![CI](https://github.com/<your-username>/customer-churn-ml/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3-green)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Predicts which telecom customers are about to cancel, explains **why** for each one, and suggests
what a retention team could offer. An end-to-end machine learning project: data cleaning, feature
engineering, model comparison, threshold tuning, SHAP explanations, a REST API, a web app, tests,
Docker and CI.

| Score one customer | Score a whole file |
|---|---|
| ![Single customer prediction with SHAP reasons](docs/images/app_result.jpg) | ![Batch scoring of 200 customers](docs/images/app_batch.jpg) |

## Results

Three models, 5-fold stratified cross-validation on 5,634 customers, then one final check on
1,409 held-out customers:

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| **Logistic Regression** (selected) | 0.846 ± 0.011 | 0.842 |
| Random Forest | 0.847 ± 0.009 | 0.842 |
| XGBoost | 0.846 ± 0.010 | 0.844 |

**The three models tie.** The gaps (≤ 0.001) are ten times smaller than the cross-validation noise, so
the project applies the one-standard-error rule and ships the simplest model within one standard
deviation of the top score: Logistic Regression. It is 3.6 KB, answers in milliseconds, and its
explanations are exact.

**Tuning the threshold matters more than the choice of model.** On the test set:

| Decision threshold | Recall (leavers caught) | Precision | Leavers missed |
|---|---|---|---|
| 0.50 (default) | 79% | 50% | 78 of 374 |
| **0.32 (tuned for F2)** | **92%** | 44% | **29 of 374** |

**What drives churn** (mean |SHAP| on the test set): months as a customer, contract type, internet
service (fiber churns more), monthly charges and online security.

| | |
|---|---|
| ![ROC curves](docs/images/roc_curves.png) | ![Feature importance](docs/images/feature_importance.png) |
| ![Confusion matrix](docs/images/confusion_matrix.png) | ![Precision and recall by threshold](docs/images/threshold.png) |

Exploratory analysis is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): 42.7% of
month-to-month customers left against 2.8% on two-year contracts, and churn is 47.4% in the first
year.

## How it works

```mermaid
flowchart LR
    A[Raw CSV<br/>7,043 customers] --> B[Clean<br/>data.py]
    B --> C[Engineer features<br/>features.py]
    C --> D[Compare 3 models<br/>5-fold CV]
    D --> E[Tune threshold<br/>F2 on out-of-fold]
    E --> F[(model.joblib)]
    F --> G[FastAPI<br/>/predict]
    F --> H[Streamlit app]
    G -. CHURN_API_URL .-> H
    F --> I[SHAP<br/>top 5 reasons]
```

1. **Data**: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043
   customers, 19 input features, 26.5% churn rate. `TotalCharges` is blank for 11 customers
   with `tenure = 0`; they have not been billed yet, so the value is set to 0 rather than dropped.
2. **Features**: one-hot encoding and scaling inside a single scikit-learn `Pipeline` (no leakage
   during cross-validation, one file to deploy), plus three engineered features:
   `avg_monthly_spend`, `num_services` and `tenure_group`.
3. **Models**: Logistic Regression, Random Forest and XGBoost, all weighted for the class
   imbalance and compared with 5-fold stratified cross-validation on the training set.
4. **Threshold**: missing a customer who leaves costs more than a retention offer sent by mistake,
   so the decision threshold maximises F2 (recall weighted twice) on out-of-fold predictions. The
   test set is used once, at the end.
5. **Explanations**: SHAP values per prediction, summed back from one-hot columns to the original
   business feature (`Contract`, not `Contract_Month-to-month`), then mapped to retention actions.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .

python -m churn.train              # downloads the data, trains, writes models/ reports/ docs/images/
pytest                             # tests run on synthetic data, no download needed

uvicorn api.main:app --reload      # API docs at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py # app at http://localhost:8501
```

Or run the API and the app together with Docker:

```bash
docker compose up --build
```

A trained model is committed in `models/`, so the API and the app work right after cloning.

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Service status and loaded model |
| `GET` | `/model/metrics` | Evaluation results from training |
| `POST` | `/predict` | Score one customer, with the top 5 factors and retention actions |
| `POST` | `/predict/batch` | Score up to 5,000 customers |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
  "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.7, "TotalCharges": 287.1}'
```

Response (shortened):

```json
{
  "churn_probability": 0.9172,
  "will_churn": true,
  "risk_level": "high",
  "threshold": 0.32,
  "model": "Logistic Regression",
  "top_factors": [
    {"label": "Months as a customer", "value": 3, "impact": 1.17, "direction": "raises risk"},
    {"label": "Internet service", "value": "Fiber optic", "impact": 0.53, "direction": "raises risk"},
    {"label": "Contract", "value": "Month-to-month", "impact": 0.52, "direction": "raises risk"}
  ],
  "recommendations": [
    "New customer: schedule an onboarding check-in call in the first months.",
    "Review fiber plan pricing and service quality for this customer.",
    "Offer a discount for moving to a one- or two-year contract."
  ]
}
```

## Project structure

```
customer-churn-ml/
├── src/churn/
│   ├── config.py        paths, column names, constants
│   ├── data.py          download, clean, normalise records
│   ├── features.py      engineered features + preprocessing pipeline
│   ├── train.py         CV model comparison, threshold tuning, saving
│   ├── evaluate.py      metrics and charts
│   ├── explain.py       SHAP values grouped by business feature
│   ├── predict.py       scoring used by both the API and the app
│   └── schemas.py       Pydantic request/response models
├── api/main.py          FastAPI service
├── app/streamlit_app.py Streamlit app (3 pages)
├── notebooks/01_eda.ipynb   exploratory analysis
├── tests/               pytest: data, features, predictions, API
├── models/ reports/     trained model and metrics
├── docs/images/         charts generated by training
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml   ruff + pytest on every push
```

## What I would do next

- Hyperparameter search with Optuna and probability calibration.
- Set the threshold from real costs (customer lifetime value vs. cost of an offer).
- Monitor data drift and retrain on a schedule; A/B test the retention actions.

## License

MIT. The dataset is IBM sample data, published in
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d).
