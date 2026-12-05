"""Train and compare Logistic Regression, Decision Tree, and Random Forest models."""

from pathlib import Path
import sys
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# Resolve project root and module paths from __file__ for any-cwd execution
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
MEMBER1_DIR = BASE_DIR / "member1_model"

for path in (str(CURRENT_DIR), str(MEMBER1_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from evaluation import (
    RESULTS_DIR,
    TEST_DATA_PATH,
    compute_metrics,
    load_test_split,
    save_confusion_matrices,
    save_model_comparison_chart,
)
from load_data import DEFAULT_DATA_PATH, load_transactions, sample_balanced_subset
from preprocessing import build_preprocessor, split_features_target


def recreate_train_split(random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Recreate the exact 80/20 stratified train/test split using member1_model helpers."""
    df = load_transactions(DEFAULT_DATA_PATH)
    sampled_df = sample_balanced_subset(df, genuine_sample_size=300_000, random_state=random_state)
    return split_features_target(sampled_df, test_size=0.2, random_state=random_state)


def get_candidate_models(random_state: int = 42) -> dict[str, object]:
    """Return candidate classifiers with required class-imbalance settings."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def run_comparison() -> None:
    """Train all candidate models, evaluate on models/test_data.pkl, and save artifacts."""
    # Load saved test split and recreate matching training split with the same seed
    X_test, y_test = load_test_split(TEST_DATA_PATH)
    X_train, X_test_recreated, y_train, y_test_recreated = recreate_train_split(random_state=42)

    if not X_test.index.equals(X_test_recreated.index) or not y_test.equals(y_test_recreated):
        raise ValueError("Recreated test split does not match models/test_data.pkl.")

    results: list[dict[str, float | str]] = []
    predictions_by_model: dict[str, object] = {}

    for model_name, classifier in get_candidate_models(random_state=42).items():
        # Reuse the exact ColumnTransformer preprocessing from member1_model
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        predictions_by_model[model_name] = y_pred
        results.append(compute_metrics(y_test, y_pred, model_name=model_name))

    results_df = pd.DataFrame(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_csv_path = RESULTS_DIR / "results.csv"
    results_df.to_csv(results_csv_path, index=False)

    cm_path = save_confusion_matrices(
        y_test,
        predictions_by_model,
        RESULTS_DIR / "confusion_matrix.png",
    )
    chart_path = save_model_comparison_chart(
        results_df,
        RESULTS_DIR / "model_comparison.png",
    )

    best_row = results_df.sort_values(by="f1", ascending=False).iloc[0]

    print("Model Comparison Results (Fraud Class = 1):")
    print(results_df.to_string(index=False))
    print(f"\nBest model by fraud F1: {best_row['model']} (F1 = {best_row['f1']:.4f})")
    print(f"Saved results CSV to: {results_csv_path}")
    print(f"Saved confusion matrices to: {cm_path}")
    print(f"Saved comparison chart to: {chart_path}")


if __name__ == "__main__":
    run_comparison()
