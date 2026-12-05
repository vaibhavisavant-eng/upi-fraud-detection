"""Exploratory data analysis on the full PaySim transactions dataset."""

from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

# Use non-interactive backend so plots save reliably without a display
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Resolve paths from __file__ so the script runs from any working directory
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
DATA_PATH = BASE_DIR / "dataset" / "transactions.csv"
RESULTS_DIR = CURRENT_DIR / "results"


def load_full_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load only columns needed for full-dataset EDA to minimize memory usage."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    return pd.read_csv(
        data_path,
        usecols=["type", "amount", "isFraud"],
        dtype={"type": "category", "amount": "float64", "isFraud": "int8"},
    )


def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute total, genuine, fraud counts and fraud percentage."""
    total_count = int(len(df))
    fraud_count = int((df["isFraud"] == 1).sum())
    genuine_count = total_count - fraud_count
    fraud_pct = (fraud_count / total_count * 100.0) if total_count > 0 else 0.0

    return pd.DataFrame(
        [
            {
                "total_transactions": total_count,
                "genuine_count": genuine_count,
                "fraud_count": fraud_count,
                "fraud_percentage": fraud_pct,
            }
        ]
    )


def compute_fraud_by_type(df: pd.DataFrame) -> pd.DataFrame:
    """Compute transaction counts, fraud counts, and fraud % grouped by type."""
    grouped = (
        df.groupby("type", observed=False)["isFraud"]
        .agg(total_count="count", fraud_count="sum")
        .reset_index()
    )
    grouped["genuine_count"] = grouped["total_count"] - grouped["fraud_count"]
    grouped["fraud_percentage"] = np.where(
        grouped["total_count"] > 0,
        grouped["fraud_count"] / grouped["total_count"] * 100.0,
        0.0,
    )
    return grouped.sort_values(by="total_count", ascending=False).reset_index(drop=True)


def save_fraud_bar_chart(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save bar chart comparing genuine vs. fraud transaction counts."""
    row = summary_df.iloc[0]
    labels = ["Genuine (0)", "Fraud (1)"]
    counts = [int(row["genuine_count"]), int(row["fraud_count"])]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts, color=["#2b6cb0", "#e53e3e"], width=0.55)
    ax.set_yscale("log")
    ax.set_title("Transaction Class Distribution (Log Scale)")
    ax.set_ylabel("Number of Transactions (log scale)")

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count * 1.15,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(1, max(counts) * 5)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_fraud_pie_chart(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save pie chart showing genuine vs. fraud transaction share."""
    row = summary_df.iloc[0]
    counts = [int(row["genuine_count"]), int(row["fraud_count"])]
    labels = [
        f"Genuine ({counts[0]:,})",
        f"Fraud ({counts[1]:,})",
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pie(
        counts,
        labels=labels,
        autopct="%1.3f%%",
        startangle=140,
        colors=["#2b6cb0", "#e53e3e"],
        explode=(0.0, 0.12),
    )
    ax.set_title("Genuine vs. Fraud Transaction Proportion")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_transaction_types_chart(by_type_df: pd.DataFrame, output_path: Path) -> None:
    """Save bar chart of total transaction counts by transaction type."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=by_type_df, x="type", y="total_count", color="#3182ce", ax=ax)
    ax.set_title("Transactions by Type (Full Dataset)")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Count")

    for container in ax.containers:
        ax.bar_label(container, labels=[f"{int(v):,}" for v in container.datavalues], fontsize=9, padding=3)

    ax.set_ylim(0, by_type_df["total_count"].max() * 1.12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_fraud_by_type_chart(by_type_df: pd.DataFrame, output_path: Path) -> None:
    """Save bar chart of fraud transaction counts by transaction type."""
    ordered = by_type_df.sort_values(by="fraud_count", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=ordered, x="type", y="fraud_count", color="#e53e3e", ax=ax)
    ax.set_title("Fraud Count by Transaction Type")
    ax.set_xlabel("Transaction Type")
    ax.set_ylabel("Fraud Count")

    for container in ax.containers:
        ax.bar_label(container, labels=[f"{int(v):,}" for v in container.datavalues], fontsize=9, padding=3)

    ax.set_ylim(0, max(ordered["fraud_count"].max(), 1) * 1.15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_amount_distribution_chart(df: pd.DataFrame, output_path: Path) -> None:
    """Save log-scale histogram of transaction amounts for genuine and fraud rows."""
    # Filter strictly positive amounts for log-spaced bins
    positive_df = df[df["amount"] > 0]
    genuine_amounts = positive_df.loc[positive_df["isFraud"] == 0, "amount"].to_numpy()
    fraud_amounts = positive_df.loc[positive_df["isFraud"] == 1, "amount"].to_numpy()

    min_amt = max(float(positive_df["amount"].min()), 1e-2)
    max_amt = float(positive_df["amount"].max())
    bins = np.logspace(np.log10(min_amt), np.log10(max_amt), 60)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(genuine_amounts, bins=bins, alpha=0.65, label="Genuine (0)", color="#2b6cb0")
    ax.hist(fraud_amounts, bins=bins, alpha=0.80, label="Fraud (1)", color="#e53e3e")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Transaction Amount Distribution (Log-Log Scale)")
    ax.set_xlabel("Transaction Amount (log scale)")
    ax.set_ylabel("Transaction Count (log scale)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_analysis() -> None:
    """Execute full-dataset EDA, print stats, and save CSVs and plots."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_full_dataset(DATA_PATH)
    summary_df = compute_summary(df)
    by_type_df = compute_fraud_by_type(df)

    summary_csv_path = RESULTS_DIR / "summary.csv"
    by_type_csv_path = RESULTS_DIR / "fraud_by_type.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    by_type_df.to_csv(by_type_csv_path, index=False)

    save_fraud_bar_chart(summary_df, RESULTS_DIR / "fraud_bar_chart.png")
    save_fraud_pie_chart(summary_df, RESULTS_DIR / "fraud_pie_chart.png")
    save_transaction_types_chart(by_type_df, RESULTS_DIR / "transaction_types.png")
    save_amount_distribution_chart(df, RESULTS_DIR / "amount_distribution.png")
    save_fraud_by_type_chart(by_type_df, RESULTS_DIR / "fraud_by_type.png")

    row = summary_df.iloc[0]
    print("Full Dataset Summary:")
    print(f"Total Transactions : {int(row['total_transactions']):,}")
    print(f"Genuine Count      : {int(row['genuine_count']):,}")
    print(f"Fraud Count        : {int(row['fraud_count']):,}")
    print(f"Fraud Percentage   : {row['fraud_percentage']:.4f}%")
    print("\nFraud Count by Transaction Type:")
    print(by_type_df.to_string(index=False))
    print(f"\nSaved analysis outputs to: {RESULTS_DIR}")


if __name__ == "__main__":
    run_analysis()
