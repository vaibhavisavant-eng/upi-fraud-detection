"""Preprocessing, engineered features, and stratified splitting for fraud detection."""

from pathlib import Path
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

# Ensure project root is on sys.path so pickle paths resolve as member1_model.preprocessing
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from member1_model.load_data import FEATURE_COLUMNS, TARGET_COLUMN

CATEGORICAL_FEATURES = ["type"]
RAW_NUMERIC_FEATURES = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_FEATURES]
ENGINEERED_FEATURES = [
    "errorBalanceOrig",
    "errorBalanceDest",
    "isDrained",
    "destWasEmpty",
]
ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute PaySim balance-error and account-state features from the 7 raw columns."""
    out = df.copy()
    out["errorBalanceOrig"] = out["newbalanceOrig"] + out["amount"] - out["oldbalanceOrg"]
    out["errorBalanceDest"] = out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]
    out["isDrained"] = ((out["newbalanceOrig"] == 0) & (out["oldbalanceOrg"] > 0)).astype("int8")
    out["destWasEmpty"] = (out["oldbalanceDest"] == 0).astype("int8")
    return out


def split_features_target(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split raw 7 features and target with stratification to preserve fraud ratio."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor() -> Pipeline:
    """Build pipeline step that engineers features, one-hot encodes 'type', and passes numerics."""
    feature_step = FunctionTransformer(add_engineered_features, validate=False)
    column_step = ColumnTransformer(
        transformers=[
            ("type_encoder", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", ALL_NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("feature_engineering", feature_step),
            ("column_transform", column_step),
        ]
    )
