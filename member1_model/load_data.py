"""Data loading and sampling utilities for PaySim fraud detection."""

from pathlib import Path
import pandas as pd

# Project root resolved from this file so paths work from any working directory
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "dataset" / "transactions.csv"

# Only load needed features and target; excludes nameOrig, nameDest, isFlaggedFraud
FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
TARGET_COLUMN = "isFraud"

# Compact dtypes to keep memory usage low on ~6M PaySim rows
COLUMN_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
}


def load_transactions(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load required PaySim columns from CSV using absolute path resolution."""
    resolved_path = Path(data_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {resolved_path}")

    selected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    df = pd.read_csv(
        resolved_path,
        usecols=selected_columns,
        dtype=COLUMN_DTYPES,
    )
    return df


def sample_balanced_subset(
    df: pd.DataFrame,
    genuine_sample_size: int = 300_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Keep all fraud rows and randomly sample genuine rows, then shuffle."""
    fraud_df = df[df[TARGET_COLUMN] == 1]
    genuine_df = df[df[TARGET_COLUMN] == 0]

    # Cap sample size in case a smaller test file is used
    n_genuine = min(genuine_sample_size, len(genuine_df))
    genuine_sample = genuine_df.sample(n=n_genuine, random_state=random_state)

    combined_df = pd.concat([fraud_df, genuine_sample], axis=0)
    return combined_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
