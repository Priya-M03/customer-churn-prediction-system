"""Shared evaluation plots (confusion matrix, ROC, PR, calibration curve),
used identically by every model's evaluate.py so plots are visually and
methodologically consistent across models."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def plot_confusion_matrix(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc_curve(y_true, y_prob, title, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pr_curve(y_true, y_prob, title, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax)
    baseline_rate = y_true.mean()
    ax.axhline(baseline_rate, linestyle="--", color="grey", label=f"No-skill ({baseline_rate:.3f})")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_calibration_curve(y_true, y_prob, title, path, n_bins=10):
    fig, ax = plt.subplots(figsize=(5, 5))
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    ax.plot(prob_pred, prob_true, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_top_k_capture(df, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(df["top_k_pct"], df["capture_rate"] * 100, marker="o", label="Model")
    ax.plot([0, 100], [0, 100], linestyle="--", color="grey", label="Random targeting")
    ax.set_xlabel("Top-K % of customers targeted (by predicted churn probability)")
    ax.set_ylabel("Churn capture rate (%)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_feature_importance(df, title, path, value_col="gain", top_n=20):
    top = df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(top["feature"], top[value_col])
    ax.set_xlabel(value_col.capitalize())
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
