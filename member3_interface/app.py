"""Simplified single-page Streamlit Fraud Checker for PaySim transactions."""

import math
from pathlib import Path
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Resolve project paths from __file__ so the app runs from any working directory
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"

# Exact model input columns required by the trained pipeline
FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
FRAUD_THRESHOLD = 0.5

# One-click sample presets matching PaySim schema
LEGITIMATE_SAMPLE = {
    "step": 10,
    "type": "PAYMENT",
    "amount": 1200.0,
    "oldbalanceOrg": 15000.0,
    "newbalanceOrig": 13800.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

FRAUD_SAMPLE = {
    "step": 250,
    "type": "TRANSFER",
    "amount": 250000.0,
    "oldbalanceOrg": 250000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

CUSTOM_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none;
}
.hero-banner {
    background: linear-gradient(135deg, #0F2942 0%, #134E4A 100%);
    border: 1px solid rgba(20, 184, 166, 0.35);
    border-radius: 14px;
    padding: 1.25rem 1.75rem;
    margin-bottom: 1.25rem;
}
.hero-banner h1 {
    margin: 0 0 0.3rem 0;
    font-size: 1.7rem;
    color: #F0F4F8;
}
.hero-banner p {
    margin: 0;
    color: #CBD5E1;
    font-size: 0.96rem;
}
[data-testid="stMetric"] {
    background-color: #1C2541;
    border: 1px solid rgba(20, 184, 166, 0.28);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
.result-card {
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin: 0.9rem 0 1rem 0;
}
.result-legit {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(20, 184, 166, 0.08));
    border: 2px solid #10B981;
}
.result-fraud {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.20), rgba(185, 28, 28, 0.10));
    border: 2px solid #EF4444;
}
.result-title-legit {
    color: #34D399;
    font-size: 1.65rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
}
.result-title-fraud {
    color: #F87171;
    font-size: 1.65rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
}
.result-subtitle {
    color: #E2E8F0;
    font-size: 1.02rem;
    margin: 0;
}
</style>
"""


@st.cache_resource
def load_fraud_model(model_path: Path):
    """Load and cache the trained sklearn fraud detection pipeline."""
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def init_single_input_state() -> None:
    """Initialize session state keys for single-transaction inputs."""
    defaults = {
        "fd_step": 1,
        "fd_type": "PAYMENT",
        "fd_amount": 1000.0,
        "fd_oldbalanceOrg": 5000.0,
        "fd_newbalanceOrig": 4000.0,
        "fd_oldbalanceDest": 0.0,
        "fd_newbalanceDest": 0.0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_sample_to_state(sample: dict) -> None:
    """Populate single-transaction input widgets from a sample preset."""
    st.session_state["fd_step"] = int(sample["step"])
    st.session_state["fd_type"] = str(sample["type"])
    st.session_state["fd_amount"] = float(sample["amount"])
    st.session_state["fd_oldbalanceOrg"] = float(sample["oldbalanceOrg"])
    st.session_state["fd_newbalanceOrig"] = float(sample["newbalanceOrig"])
    st.session_state["fd_oldbalanceDest"] = float(sample["oldbalanceDest"])
    st.session_state["fd_newbalanceDest"] = float(sample["newbalanceDest"])


def validate_single_transaction(row: dict) -> list[str]:
    """Validate single-transaction inputs before prediction."""
    errors: list[str] = []

    for field in FEATURE_COLUMNS:
        value = row.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"Missing required input for `{field}`.")
        elif isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            errors.append(f"`{field}` must be a finite number.")

    if errors:
        return errors

    tx_type = str(row["type"])
    if tx_type not in TRANSACTION_TYPES:
        errors.append(f"`type` must be one of: {', '.join(TRANSACTION_TYPES)}.")

    try:
        if int(row["step"]) < 1:
            errors.append("`step` must be an integer >= 1.")
    except (TypeError, ValueError):
        errors.append("`step` must be a valid integer.")

    numeric_fields = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    for field in numeric_fields:
        try:
            num_val = float(row[field])
        except (TypeError, ValueError):
            errors.append(f"`{field}` must be a valid number.")
            continue
        if math.isnan(num_val) or math.isinf(num_val):
            errors.append(f"`{field}` must be a finite number.")
        elif num_val < 0:
            errors.append(f"`{field}` cannot be negative.")
        elif field == "amount" and num_val == 0:
            errors.append("`amount` must be greater than zero.")

    return errors


def validate_batch_dataframe(batch_df: pd.DataFrame) -> list[str]:
    """Validate uploaded CSV columns and contents before batch prediction."""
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

    return errors


def explain_risk_reasons(row: dict, fraud_prob: float) -> list[str]:
    """Return 2 to 3 plain-language risk or safety reasons for a transaction."""
    risk_reasons: list[str] = []
    safe_reasons: list[str] = []

    tx_type = str(row["type"])
    amount = float(row["amount"])
    old_org = float(row["oldbalanceOrg"])
    new_orig = float(row["newbalanceOrig"])
    old_dest = float(row["oldbalanceDest"])
    new_dest = float(row["newbalanceDest"])

    if old_org > 0 and new_orig == 0:
        risk_reasons.append("Sender balance drained to zero")
    elif new_orig > 0:
        safe_reasons.append("Sender retained a positive balance after transaction")

    if old_dest == 0:
        risk_reasons.append("Receiver had zero balance before")
    else:
        safe_reasons.append("Receiver account had an existing balance")

    if tx_type in ("TRANSFER", "CASH_OUT"):
        risk_reasons.append(f"High-risk transaction channel ({tx_type})")
    else:
        safe_reasons.append(f"Lower-risk transaction channel ({tx_type})")

    if amount > 0 and abs(amount - old_org) < 1e-6:
        risk_reasons.append("Transaction amount matches full sender balance")
    if amount > 0 and new_dest == old_dest and tx_type in ("TRANSFER", "CASH_OUT"):
        risk_reasons.append("Receiver balance did not increase after transfer")
    if amount >= 100_000:
        risk_reasons.append("Unusually large transaction amount")
    elif amount < 50_000:
        safe_reasons.append("Transaction amount is within typical range")

    ordered = (risk_reasons + safe_reasons) if fraud_prob >= FRAUD_THRESHOLD else (safe_reasons + risk_reasons)
    return ordered[:3]


def build_probability_gauge(fraud_prob: float) -> go.Figure:
    """Create a Plotly gauge figure displaying fraud probability (0-100%)."""
    pct = round(float(fraud_prob) * 100.0, 2)
    bar_color = "#EF4444" if fraud_prob >= FRAUD_THRESHOLD else "#14B8A6"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"color": "#F0F4F8", "size": 34}},
            title={"text": "Fraud Probability", "font": {"color": "#CBD5E1", "size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color},
                "bgcolor": "#0B132B",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 30], "color": "rgba(20, 184, 166, 0.22)"},
                    {"range": [30, 50], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [50, 100], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F0F4F8"},
    )
    return fig


def render_result_card(row: dict, fraud_prob: float) -> None:
    """Render large verdict card, percentage, Plotly gauge, and 2-3 risk reasons."""
    is_fraud = fraud_prob >= FRAUD_THRESHOLD
    pct = fraud_prob * 100.0
    reasons = explain_risk_reasons(row, fraud_prob)

    card_cls = "result-fraud" if is_fraud else "result-legit"
    title_cls = "result-title-fraud" if is_fraud else "result-title-legit"
    verdict_text = "FRAUD ALERT" if is_fraud else "LEGITIMATE TRANSACTION"

    st.markdown(
        f"""
        <div class="result-card {card_cls}">
            <div class="{title_cls}">{verdict_text}</div>
            <p class="result-subtitle">
                Fraud Probability: <strong>{pct:.2f}%</strong> (Threshold: 50.00%)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gauge_col, reason_col = st.columns([1.15, 1])
    with gauge_col:
        st.plotly_chart(build_probability_gauge(fraud_prob), width="stretch")
    with reason_col:
        st.markdown("#### Key Risk Reasons")
        for reason in reasons:
            st.markdown(f"- {reason}")


def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    """Run fraud probability and label prediction for every row in a DataFrame."""
    probs = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    result_df = df.copy()
    result_df["fraud_probability"] = probs.round(4)
    result_df["prediction"] = [
        "FRAUD ALERT" if p >= FRAUD_THRESHOLD else "LEGITIMATE TRANSACTION" for p in probs
    ]
    return result_df


def build_sample_csv_bytes() -> bytes:
    """Generate downloadable sample CSV bytes with legitimate and fraud rows."""
    sample_df = pd.DataFrame(
        [
            LEGITIMATE_SAMPLE,
            FRAUD_SAMPLE,
            {
                "step": 142,
                "type": "CASH_OUT",
                "amount": 180000.0,
                "oldbalanceOrg": 180000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 50000.0,
                "newbalanceDest": 230000.0,
            },
        ]
    )[FEATURE_COLUMNS]
    return sample_df.to_csv(index=False).encode("utf-8")


def render_single_tab(model) -> None:
    """Render centered single-transaction form, sample buttons, and result card."""
    init_single_input_state()

    _, center_col, _ = st.columns([0.8, 2.4, 0.8])
    with center_col:
        with st.container(border=True):
            btn_col1, btn_col2 = st.columns(2)
            btn_col1.button(
                "Load Legitimate Example",
                on_click=apply_sample_to_state,
                args=(LEGITIMATE_SAMPLE,),
                width="stretch",
            )
            btn_col2.button(
                "Load Fraud Example",
                on_click=apply_sample_to_state,
                args=(FRAUD_SAMPLE,),
                width="stretch",
            )

            with st.form("fraud_checker_form"):
                col1, col2 = st.columns(2)
                with col1:
                    tx_type = st.selectbox("type", TRANSACTION_TYPES, key="fd_type")
                    amount = st.number_input("amount", step=100.0, format="%.2f", key="fd_amount")
                    old_org = st.number_input(
                        "oldbalanceOrg (sender old balance)",
                        step=100.0,
                        format="%.2f",
                        key="fd_oldbalanceOrg",
                    )
                    step = st.number_input("step (time step >= 1)", min_value=1, step=1, key="fd_step")
                with col2:
                    new_orig = st.number_input(
                        "newbalanceOrig (sender new balance)",
                        step=100.0,
                        format="%.2f",
                        key="fd_newbalanceOrig",
                    )
                    old_dest = st.number_input(
                        "oldbalanceDest (receiver old balance)",
                        step=100.0,
                        format="%.2f",
                        key="fd_oldbalanceDest",
                    )
                    new_dest = st.number_input(
                        "newbalanceDest (receiver new balance)",
                        step=100.0,
                        format="%.2f",
                        key="fd_newbalanceDest",
                    )

                submitted = st.form_submit_button(
                    "Check Transaction",
                    type="primary",
                    width="stretch",
                )

        if not submitted:
            return

        if model is None:
            st.warning(f"Model file not found at `{MODEL_PATH}`. Run `member1_model/train.py` first.")
            return

        row = {
            "step": step,
            "type": tx_type,
            "amount": amount,
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
        }
        errors = validate_single_transaction(row)
        if errors:
            for err in errors:
                st.error(err)
            return

        clean_row = {
            "step": int(row["step"]),
            "type": str(row["type"]),
            "amount": float(row["amount"]),
            "oldbalanceOrg": float(row["oldbalanceOrg"]),
            "newbalanceOrig": float(row["newbalanceOrig"]),
            "oldbalanceDest": float(row["oldbalanceDest"]),
            "newbalanceDest": float(row["newbalanceDest"]),
        }
        input_df = pd.DataFrame([clean_row], columns=FEATURE_COLUMNS)
        fraud_prob = float(model.predict_proba(input_df)[0][1])
        render_result_card(clean_row, fraud_prob)


def render_batch_tab(model) -> None:
    """Render CSV batch upload, validation, prediction table, and download button."""
    st.download_button(
        label="Download sample CSV",
        data=build_sample_csv_bytes(),
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload transactions CSV", type=["csv"])
    if uploaded_file is None:
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    batch_errors = validate_batch_dataframe(batch_df)
    if batch_errors:
        for err in batch_errors:
            st.error(err)
        return

    if model is None:
        st.warning(f"Model file not found at `{MODEL_PATH}`. Run `member1_model/train.py` first.")
        return

    result_df = predict_batch(model, batch_df)
    fraud_count = int((result_df["prediction"] == "FRAUD ALERT").sum())
    legit_count = len(result_df) - fraud_count

    b1, b2, b3 = st.columns(3)
    b1.metric("Rows Processed", f"{len(result_df):,}")
    b2.metric("Legitimate", f"{legit_count:,}")
    b3.metric("Fraud Alerts", f"{fraud_count:,}")

    st.dataframe(result_df, width="stretch")

    st.download_button(
        label="Download predictions CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    """Configure single-page Fraud Checker layout and render tabs."""
    st.set_page_config(
        page_title="UPI Fraud Checker",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>UPI Transaction Fraud Checker</h1>
            <p>Check individual transactions or upload a CSV batch for instant fraud risk scoring.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model = load_fraud_model(MODEL_PATH)
    if model is None:
        st.warning(f"Trained model not found at `{MODEL_PATH}`.")

    single_tab, batch_tab = st.tabs(["Single Transaction", "CSV Batch Upload"])
    with single_tab:
        render_single_tab(model)
    with batch_tab:
        render_batch_tab(model)

    st.divider()
    st.caption("Prototype trained on simulated PaySim data, not real UPI data.")


if __name__ == "__main__":
    main()
