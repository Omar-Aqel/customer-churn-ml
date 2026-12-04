"""Metrics and charts for model evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

INK = "#1C1917"
MUTED = "#78716C"
GRID = "#E7E5E4"
ACCENT = "#0F766E"
RISK = "#B42318"
SERIES = ["#0F766E", "#B54708", "#1D4ED8"]

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    }
)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Threshold-free (ROC-AUC, PR-AUC) and threshold-based metrics."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
    }


def best_threshold(y_true, proba, beta: float = 2.0) -> float:
    """Threshold that maximises F-beta. beta=2 weights recall twice as much as precision:
    missing a customer who leaves costs more than a retention offer sent by mistake."""
    candidates = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y_true, (proba >= t).astype(int), beta=beta) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def plot_roc(y_true, probas: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for color, (name, proba) in zip(SERIES, probas.items(), strict=False):
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves on the test set")
    ax.legend(loc="lower right", frameon=False)
    _save(fig, path)


def plot_confusion(y_true, proba, threshold: float, path: Path) -> None:
    cm = confusion_matrix(y_true, (proba >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(cm, cmap="Greens")
    ax.grid(False)
    labels = ["Stays", "Leaves"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix (threshold {threshold:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    _save(fig, path)


def plot_threshold(y_true, proba, threshold: float, path: Path) -> None:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(thresholds, precision[:-1], color=ACCENT, lw=2, label="Precision")
    ax.plot(thresholds, recall[:-1], color=RISK, lw=2, label="Recall")
    ax.axvline(threshold, color=INK, lw=1, ls="--")
    ax.text(threshold + 0.01, 0.05, f"chosen {threshold:.2f}", color=INK)
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Precision and recall by threshold", ylim=(0, 1.02))
    ax.legend(frameon=False)
    _save(fig, path)


def plot_importance(importance: pd.Series, labels: dict[str, str], path: Path, top: int = 12) -> None:
    data = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 5))
    ax.barh([labels.get(i, i) for i in data.index], data.values, color=ACCENT)
    ax.set(xlabel="Mean |SHAP value|", title="What drives churn predictions")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_model_comparison(cv_results: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(cv_results.index[::-1], cv_results["cv_roc_auc_mean"][::-1],
            xerr=cv_results["cv_roc_auc_std"][::-1], color=SERIES[: len(cv_results)][::-1])
    lo = max(0.5, cv_results["cv_roc_auc_mean"].min() - 0.05)
    ax.set(xlim=(lo, 1.0), xlabel="ROC-AUC (5-fold CV, mean ± std)", title="Model comparison")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
