"""Train RandomForest fraud detection pipeline and save model and test split."""

from pathlib import Path
import sys
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

# Resolve project root from __file__ for any-cwd execution and consistent pickle paths
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from member1_model.load_data import load_transactions, sample_balanced_subset
from member1_model.preprocessing import build_preprocessor, split_features_target

DATA_PATH = BASE_DIR / "dataset" / "transactions.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "fraud_model.pkl"
TEST_DATA_PATH = MODELS_DIR / "test_data.pkl"


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Build sklearn Pipeline with preprocessing and RandomForestClassifier."""
    preprocessor = build_preprocessor()
    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate() -> None:
    """Load data, sample subset, train pipeline, print fraud metrics, and save artifacts."""
    # 1. Load only the allowed PaySim columns
    df = load_transactions(DATA_PATH)

    # 2. Keep all fraud rows + 300k random genuine rows
    sampled_df = sample_balanced_subset(df, genuine_sample_size=300_000, random_state=42)

    # 3. Stratified 80/20 train-test split
    X_train, X_test, y_train, y_test = split_features_target(
        sampled_df,
        test_size=0.2,
        random_state=42,
    )

    # 4. Fit the preprocessing + RandomForest pipeline
    pipeline = build_pipeline(random_state=42)
    pipeline.fit(X_train, y_train)

    # 5. Evaluate fraud class (label=1) precision, recall, and F1 on test split
    y_pred = pipeline.predict(X_test)
    fraud_precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    fraud_recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    fraud_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

    print("Test Set Evaluation (Fraud Class = 1)")
    print(f"Precision : {fraud_precision:.4f}")
    print(f"Recall    : {fraud_recall:.4f}")
    print(f"F1 Score  : {fraud_f1:.4f}")

    # 6. Persist compressed trained pipeline and held-out test split
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    joblib.dump({"X_test": X_test, "y_test": y_test}, TEST_DATA_PATH)

    model_size_bytes = MODEL_PATH.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)

    print(f"Saved model to: {MODEL_PATH} ({model_size_bytes:,} bytes / {model_size_mb:.2f} MB)")
    print(f"Saved test split to: {TEST_DATA_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
