"""Evaluation metrics and visualization utilities for fraud detection models."""

from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Use non-interactive backend for reliable image saving
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Resolve project paths from __file__ so scripts run from any working directory
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = CURRENT_DIR / "results"

MODEL_PATH = MODELS_DIR / "fraud_model.pkl"
TEST_DATA_PATH = MODELS_DIR / "test_data.pkl"


def load_test_split(test_data_path: Path | str = TEST_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load saved test split (X_test, y_test) from disk."""
    resolved_path = Path(test_data_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Test split file not found at: {resolved_path}")

    data = joblib.load(resolved_path)
    return data["X_test"], data["y_test"]


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    model_name: str,
) -> dict[str, float | str]:
    """Compute overall accuracy and fraud-class (label=1) precision, recall, F1."""
    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def save_confusion_matrices(
    y_true: pd.Series | np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path | str = RESULTS_DIR / "confusion_matrix.png",
) -> Path:
    """Plot and save confusion matrix heatmaps for one or more models."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    n_models = len(predictions_by_model)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.5), squeeze=False)
    labels = ["Genuine (0)", "Fraud (1)"]

    for ax, (model_name, y_pred) in zip(axes[0], predictions_by_model.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(model_name)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    fig.savefig(resolved_path, dpi=150)
    plt.close(fig)
    return resolved_path


def save_model_comparison_chart(
    results_df: pd.DataFrame,
    output_path: Path | str = RESULTS_DIR / "model_comparison.png",
) -> Path:
    """Plot and save grouped bar chart comparing accuracy and fraud metrics."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    metric_cols = ["accuracy", "precision", "recall", "f1"]
    melted = results_df.melt(
        id_vars="model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].str.upper()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax)

    # Annotate bar values for quick reading
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    ax.set_ylim(0.0, 1.08)
    ax.set_title("Fraud Detection Model Comparison (Test Set)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.legend(title="Metric", loc="lower right")

    plt.tight_layout()
    fig.savefig(resolved_path, dpi=150)
    plt.close(fig)
    return resolved_path


def evaluate_saved_model() -> None:
    """Evaluate the saved Random Forest pipeline on the held-out test split."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found at: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    X_test, y_test = load_test_split(TEST_DATA_PATH)
    y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred, model_name="Saved Random Forest")
    print("Saved Model Evaluation (Fraud Class = 1)")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1 Score  : {metrics['f1']:.4f}")

    cm_path = save_confusion_matrices(
        y_test,
        {"Saved Random Forest": y_pred},
        RESULTS_DIR / "confusion_matrix.png",
    )
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    evaluate_saved_model()
