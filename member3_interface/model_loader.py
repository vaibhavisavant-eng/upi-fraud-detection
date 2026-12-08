"""Cached model loading and batch/single ML inference helpers."""

from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"

# Ensure project root is importable so pickled transformers resolve cleanly
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from member3_interface.upi_rules import FEATURE_COLUMNS, FRAUD_PROB_THRESHOLD

ALLOWED_RAW_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"}


@st.cache_resource
def load_fraud_model(model_path: Path = MODEL_PATH):
    """Load and cache the trained sklearn fraud detection pipeline."""
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict_single_probability(model, model_row: dict) -> float:
    """Return fraud probability [0, 1] for one 7-column transaction dict."""
    input_df = pd.DataFrame([model_row], columns=FEATURE_COLUMNS)
    return float(model.predict_proba(input_df)[0][1])


def validate_batch_dataframe(batch_df: pd.DataFrame) -> list[str]:
    """Validate uploaded CSV columns and contents before batch inference."""
    errors: list[str] = []
    missing_cols = [col for col in FEATURE_COLUMNS if col not in batch_df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return errors

    if batch_df.empty:
        errors.append("Uploaded CSV contains no rows.")
        return errors

    if batch_df[FEATURE_COLUMNS].isnull().any().any():
        errors.append("Uploaded CSV contains missing values in required columns.")

    unknown_types = sorted(
        {str(t) for t in batch_df["type"].dropna().unique() if str(t) not in ALLOWED_RAW_TYPES}
    )
    if unknown_types:
        errors.append(
            f"Unsupported transaction type(s): {', '.join(unknown_types)}. "
            f"Allowed: {', '.join(sorted(ALLOWED_RAW_TYPES))}."
        )

    return errors


def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    """Run fraud probability prediction for every row in a DataFrame."""
    probs = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    result_df = df.copy()
    result_df["fraud_probability"] = probs.round(4)
    result_df["verdict"] = [
        "HIGH RISK" if p >= FRAUD_PROB_THRESHOLD else "SAFE" for p in probs
    ]
    return result_df
