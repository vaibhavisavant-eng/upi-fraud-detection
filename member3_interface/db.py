"""SQLite persistence and screenshot storage for UPI FraudShield."""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
DB_PATH = CURRENT_DIR / "predictions.db"
SCREENSHOTS_DIR = CURRENT_DIR / "screenshots"


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite schema for payment check history."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS payment_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                payer_name TEXT NOT NULL,
                payer_upi TEXT NOT NULL,
                payee_name TEXT NOT NULL,
                payee_upi TEXT NOT NULL,
                payment_type TEXT NOT NULL,
                mapped_type TEXT NOT NULL,
                amount REAL NOT NULL,
                note TEXT,
                sender_balance REAL NOT NULL,
                receiver_balance REAL NOT NULL,
                fraud_probability REAL NOT NULL,
                rule_flags TEXT,
                verdict TEXT NOT NULL,
                screenshot_path TEXT
            )
            """
        )


def save_screenshot(uploaded_file, transaction_id: str, screenshots_dir: Path = SCREENSHOTS_DIR) -> str | None:
    """Persist optional uploaded screenshot image to disk and return its path."""
    if uploaded_file is None:
        return None

    screenshots_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(uploaded_file.name).suffix.lower() or ".png"
    target = screenshots_dir / f"{transaction_id}{ext}"
    target.write_bytes(uploaded_file.getvalue())
    return str(target)


def save_payment_record(
    transaction_id: str,
    payer_name: str,
    payer_upi: str,
    payee_name: str,
    payee_upi: str,
    payment_type: str,
    mapped_type: str,
    amount: float,
    note: str,
    sender_balance: float,
    receiver_balance: float,
    fraud_probability: float,
    rule_flags: list[str],
    verdict: str,
    screenshot_path: str | None = None,
    timestamp: str | None = None,
    db_path: Path = DB_PATH,
) -> str:
    """Insert a payment check record into SQLite and return the timestamp used."""
    init_db(db_path)
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO payment_history (
                transaction_id, timestamp, payer_name, payer_upi, payee_name, payee_upi,
                payment_type, mapped_type, amount, note, sender_balance, receiver_balance,
                fraud_probability, rule_flags, verdict, screenshot_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_id,
                ts,
                payer_name.strip(),
                payer_upi.strip(),
                payee_name.strip(),
                payee_upi.strip(),
                payment_type,
                mapped_type,
                float(amount),
                (note or "").strip(),
                float(sender_balance),
                float(receiver_balance),
                round(float(fraud_probability), 4),
                "; ".join(rule_flags),
                verdict,
                screenshot_path,
            ),
        )
    return ts


def load_history(verdict_filter: str = "All", db_path: Path = DB_PATH) -> pd.DataFrame:
    """Query payment check history newest-first, optionally filtered by verdict."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        if verdict_filter and verdict_filter != "All":
            return pd.read_sql_query(
                "SELECT * FROM payment_history WHERE verdict = ? ORDER BY id DESC",
                conn,
                params=(verdict_filter,),
            )
        return pd.read_sql_query("SELECT * FROM payment_history ORDER BY id DESC", conn)
