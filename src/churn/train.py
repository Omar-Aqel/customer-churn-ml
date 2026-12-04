"""Train, compare and save churn models.

Run:  python -m churn.train
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn import config, evaluate
from churn.data import load_dataset
from churn.explain import DISPLAY_NAMES, global_importance
from churn.features import build_pipeline

log = logging.getLogger(__name__)


def candidate_models(y_train: pd.Series) -> dict[str, object]:
    """Three models of increasing complexity. All correct for class imbalance (~26% churn)."""
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=0.5, class_weight="balanced", random_state=config.RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=1.0,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
    }


def select_model(cv_results: pd.DataFrame) -> str:
    """One-standard-error rule: the simplest model whose CV score is within one std of the best.

    cv_results rows must be ordered from simplest to most complex. When models tie within the
    noise of cross-validation, the simpler one is faster, smaller and easier to explain.
    """
    top = cv_results["cv_roc_auc_mean"].idxmax()
    bar = cv_results.at[top, "cv_roc_auc_mean"] - cv_results.at[top, "cv_roc_auc_std"]
    return str(cv_results.index[cv_results["cv_roc_auc_mean"] >= bar][0])


def make_bundle(pipeline: Pipeline, X_train: pd.DataFrame, model_name: str,  # noqa: N803
                threshold: float, metrics: dict | None = None) -> dict:
    """Everything the API and app need to score and explain a customer."""
    engineered = pipeline.named_steps["engineer"].transform(X_train)
    background = pipeline.named_steps["preprocess"].transform(engineered).mean(axis=0)
    return {
        "pipeline": pipeline,
        "model_name": model_name,
        "threshold": float(threshold),
        "input_features": list(config.INPUT_FEATURES),
        "background_mean": background,
        "metrics": metrics or {},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> dict:
    t0 = time.perf_counter()
    X, y = load_dataset()  # noqa: N806
    X_train, X_test, y_train, y_test = train_test_split(  # noqa: N806
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    log.info("Train %d rows, test %d rows, churn rate %.1f%%", len(X_train), len(X_test), 100 * y.mean())

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    models = candidate_models(y_train)

    rows, fitted, test_probas = [], {}, {}
    for name, model in models.items():
        pipe = build_pipeline(model)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        test_probas[name] = pipe.predict_proba(X_test)[:, 1]
        rows.append({"model": name, "cv_roc_auc_mean": scores.mean(), "cv_roc_auc_std": scores.std()})
        log.info("%-20s CV ROC-AUC %.4f ± %.4f", name, scores.mean(), scores.std())

    cv_results = pd.DataFrame(rows).set_index("model").round(4)
    best_name = select_model(cv_results)
    best_pipe = fitted[best_name]
    log.info("Selected model (one-standard-error rule): %s", best_name)

    # Tune the decision threshold on out-of-fold predictions so the test set stays untouched.
    oof = cross_val_predict(build_pipeline(models[best_name]), X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    threshold = evaluate.best_threshold(y_train.to_numpy(), oof, beta=2.0)
    log.info("Tuned threshold (F2 on out-of-fold): %.2f", threshold)

    proba = test_probas[best_name]
    tn, fp, fn, tp = confusion_matrix(y_test, (proba >= threshold).astype(int)).ravel()
    metrics = {
        "dataset": {
            "rows": int(len(X)),
            "features": len(config.INPUT_FEATURES),
            "churn_rate": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "cv_results": cv_results.reset_index().to_dict(orient="records"),
        "best_model": best_name,
        "highest_cv_model": str(cv_results["cv_roc_auc_mean"].idxmax()),
        "selection_rule": "simplest model within one std of the highest CV ROC-AUC",
        "threshold": round(threshold, 2),
        "test_default_threshold": evaluate.classification_metrics(y_test, proba, 0.5),
        "test_tuned_threshold": evaluate.classification_metrics(y_test, proba, threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "test_roc_auc_all_models": {
            n: evaluate.classification_metrics(y_test, p)["roc_auc"] for n, p in test_probas.items()
        },
    }

    bundle = make_bundle(best_pipe, X_train, best_name, threshold, metrics)

    importance = global_importance(bundle, X_test)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.IMPORTANCE_PATH.write_text(
        json.dumps(
            [{"feature": f, "label": DISPLAY_NAMES.get(f, f), "importance": round(float(v), 4)}
             for f, v in importance.items()],
            indent=2,
        )
    )

    img = config.IMAGES_DIR
    evaluate.plot_model_comparison(cv_results, img / "model_comparison.png")
    evaluate.plot_roc(y_test, test_probas, img / "roc_curves.png")
    evaluate.plot_confusion(y_test.to_numpy(), proba, threshold, img / "confusion_matrix.png")
    evaluate.plot_threshold(y_test.to_numpy(), proba, threshold, img / "threshold.png")
    evaluate.plot_importance(importance, DISPLAY_NAMES, img / "feature_importance.png")

    # A demo file for the app, taken only from customers the model never trained on.
    raw = pd.read_csv(config.RAW_DATA_PATH)
    config.SAMPLE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.loc[X_test.index].sample(200, random_state=config.RANDOM_STATE).to_csv(
        config.SAMPLE_DATA_PATH, index=False
    )

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_PATH, compress=3)
    metrics["training_seconds"] = round(time.perf_counter() - t0, 1)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    log.info("Saved model to %s", config.MODEL_PATH)
    log.info("Test metrics at threshold %.2f: %s", threshold, metrics["test_tuned_threshold"])
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    np.random.seed(config.RANDOM_STATE)
    main()
