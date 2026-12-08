"""Evaluation metrics and visualization utilities for fraud detection models."""

from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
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
    y_scores: np.ndarray | None = None,
) -> dict[str, float | str]:
    """Compute fraud-class metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC)."""
    metrics: dict[str, float | str] = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }
    if y_scores is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_scores))
    return metrics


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
    """Plot grouped bar chart of 5-fold CV mean ± std across metrics."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]

    x = np.arange(len(results_df))
    width = 0.15

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for idx, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        means = results_df[f"{key}_mean"].to_numpy()
        stds = results_df[f"{key}_std"].to_numpy()
        offset = (idx - (len(metric_keys) - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"])
    ax.set_ylim(0.0, 1.12)
    ax.set_title("5-Fold Stratified CV Model Comparison (Mean ± Std)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.legend(title="Metric", loc="lower right", ncol=2)

    plt.tight_layout()
    fig.savefig(resolved_path, dpi=150)
    plt.close(fig)
    return resolved_path


def save_threshold_table(
    y_true: pd.Series | np.ndarray,
    y_scores: np.ndarray,
    output_path: Path | str = RESULTS_DIR / "threshold_table.csv",
) -> pd.DataFrame:
    """Compute and save precision, recall, and F1 across thresholds 0.3 to 0.7."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    thresholds = np.round(np.arange(0.30, 0.71, 0.05), 2)
    rows = []
    for thr in thresholds:
        y_pred = (y_scores >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            }
        )

    table_df = pd.DataFrame(rows)
    table_df.to_csv(resolved_path, index=False)
    return table_df


def save_pr_curve(
    y_true: pd.Series | np.ndarray,
    y_scores: np.ndarray,
    model_name: str,
    output_path: Path | str = RESULTS_DIR / "pr_curve.png",
) -> Path:
    """Plot and save Precision-Recall curve with AP (PR-AUC) score."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(recall, precision, color="#0D9488", linewidth=2, label=f"{model_name} (PR-AUC = {pr_auc:.4f})")
    ax.fill_between(recall, precision, alpha=0.15, color="#14B8A6")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.04)
    ax.set_title("Precision-Recall Curve (Held-Out Test Split)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(resolved_path, dpi=150)
    plt.close(fig)
    return resolved_path


def get_feature_names_from_pipeline(pipeline) -> list[str]:
    """Extract ordered feature names after preprocessing inside the sklearn Pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    col_transform = preprocessor.named_steps["column_transform"]
    ohe = col_transform.named_transformers_["type_encoder"]
    ohe_names = ohe.get_feature_names_out(["type"]).tolist()
    numeric_cols = list(col_transform.transformers_[1][2])
    return ohe_names + numeric_cols


def save_feature_importance_chart(
    pipeline,
    model_name: str,
    output_path: Path | str = RESULTS_DIR / "feature_importance.png",
) -> Path:
    """Plot and save horizontal bar chart of feature importances."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    feature_names = get_feature_names_from_pipeline(pipeline)
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        importances = np.abs(np.asarray(classifier.coef_[0], dtype=float))
    else:
        raise ValueError(f"Classifier {model_name} does not expose feature importances.")

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values(by="importance", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#0D9488")
    ax.set_title(f"Feature Importances — {model_name}")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    plt.tight_layout()
    fig.savefig(resolved_path, dpi=150)
    plt.close(fig)
    return resolved_path


def evaluate_saved_model() -> None:
    """Evaluate the saved pipeline on the held-out test split."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found at: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    X_test, y_test = load_test_split(TEST_DATA_PATH)
    y_pred = model.predict(X_test)
    y_scores = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, model_name="Saved Fraud Model", y_scores=y_scores)
    print("Saved Model Evaluation (Fraud Class = 1)")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1 Score  : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"PR-AUC    : {metrics['pr_auc']:.4f}")


if __name__ == "__main__":
    evaluate_saved_model()
