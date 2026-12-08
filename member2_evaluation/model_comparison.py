"""5-fold stratified CV comparison, best model selection by PR-AUC, and evaluation artifacts."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Resolve project root from __file__ for any-cwd execution and clean pickle paths
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from evaluation import (
    MODEL_PATH,
    RESULTS_DIR,
    TEST_DATA_PATH,
    compute_metrics,
    load_test_split,
    save_confusion_matrices,
    save_feature_importance_chart,
    save_model_comparison_chart,
    save_pr_curve,
    save_threshold_table,
)
from member1_model.load_data import DEFAULT_DATA_PATH, load_transactions, sample_balanced_subset
from member1_model.preprocessing import build_preprocessor, split_features_target

CV_SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def recreate_train_split(random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Recreate the exact 80/20 stratified train/test split using member1_model helpers."""
    df = load_transactions(DEFAULT_DATA_PATH)
    sampled_df = sample_balanced_subset(df, genuine_sample_size=300_000, random_state=random_state)
    return split_features_target(sampled_df, test_size=0.2, random_state=random_state)


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build candidate pipelines sharing the engineered-features preprocessor."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("scaler", StandardScaler(with_mean=False)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=20,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def summarize_cv_scores(model_name: str, cv_out: dict[str, np.ndarray]) -> dict[str, float | str]:
    """Summarize 5-fold CV metrics as numeric means/stds and formatted mean ± std strings."""
    row: dict[str, float | str] = {"model": model_name}
    for metric in CV_SCORING:
        scores = cv_out[f"test_{metric}"]
        mean_val = float(np.mean(scores))
        std_val = float(np.std(scores))
        row[f"{metric}_mean"] = mean_val
        row[f"{metric}_std"] = std_val
        row[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
    return row


def run_comparison() -> None:
    """Run 5-fold CV comparison, select best by PR-AUC, retrain, save model and artifacts."""
    X_test, y_test = load_test_split(TEST_DATA_PATH)
    X_train, X_test_recreated, y_train, y_test_recreated = recreate_train_split(random_state=42)

    if not X_test.index.equals(X_test_recreated.index) or not y_test.equals(y_test_recreated):
        raise ValueError("Recreated test split does not match models/test_data.pkl.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines = build_candidate_pipelines(random_state=42)

    cv_rows: list[dict[str, float | str]] = []
    for model_name, pipeline in pipelines.items():
        print(f"Running 5-fold stratified CV for {model_name}...")
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=CV_SCORING,
            n_jobs=1,
        )
        cv_rows.append(summarize_cv_scores(model_name, cv_out))

    results_df = pd.DataFrame(cv_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_csv_path = RESULTS_DIR / "results.csv"
    results_df.to_csv(results_csv_path, index=False)

    chart_path = save_model_comparison_chart(results_df, RESULTS_DIR / "model_comparison.png")

    # Select best model by mean PR-AUC
    best_row = results_df.sort_values(by="pr_auc_mean", ascending=False).iloc[0]
    best_name = str(best_row["model"])
    best_pipeline = pipelines[best_name]

    print(f"\nBest model by 5-fold CV PR-AUC: {best_name} ({best_row['pr_auc']})")
    print("Retraining best model on full training split...")
    best_pipeline.fit(X_train, y_train)

    # Save compressed pipeline under 50 MB
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    model_size_bytes = MODEL_PATH.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)
    if model_size_mb >= 50.0:
        raise ValueError(f"Saved model exceeds 50 MB limit: {model_size_mb:.2f} MB")

    # Evaluate winning model on held-out test split and save diagnostic artifacts
    y_pred = best_pipeline.predict(X_test)
    y_scores = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, y_pred, model_name=best_name, y_scores=y_scores)

    threshold_df = save_threshold_table(y_test, y_scores, RESULTS_DIR / "threshold_table.csv")
    pr_path = save_pr_curve(y_test, y_scores, best_name, RESULTS_DIR / "pr_curve.png")
    fi_path = save_feature_importance_chart(best_pipeline, best_name, RESULTS_DIR / "feature_importance.png")
    cm_path = save_confusion_matrices(y_test, {best_name: y_pred}, RESULTS_DIR / "confusion_matrix.png")

    display_cols = ["model", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    print("\n5-Fold Stratified CV Results (mean ± std):")
    print(results_df[display_cols].to_string(index=False))

    print(f"\nHeld-Out Test Split Metrics ({best_name}):")
    print(f"Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"Precision : {test_metrics['precision']:.4f}")
    print(f"Recall    : {test_metrics['recall']:.4f}")
    print(f"F1 Score  : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    print(f"PR-AUC    : {test_metrics['pr_auc']:.4f}")

    print("\nThreshold Table (0.30 to 0.70):")
    print(threshold_df.to_string(index=False))

    print(f"\nSaved best model to: {MODEL_PATH} ({model_size_bytes:,} bytes / {model_size_mb:.2f} MB)")
    print(f"Saved CV results to: {results_csv_path}")
    print(f"Saved comparison chart to: {chart_path}")
    print(f"Saved PR curve to: {pr_path}")
    print(f"Saved feature importance chart to: {fi_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    run_comparison()
