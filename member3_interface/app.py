"""UPI FraudShield — Streamlit UI entrypoint (UI layer only)."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
ANALYSIS_RESULTS_DIR = BASE_DIR / "member4_analysis" / "results"
EVAL_RESULTS_DIR = BASE_DIR / "member2_evaluation" / "results"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from member3_interface.db import load_history, save_payment_record, save_screenshot
from member3_interface.model_loader import (
    MODEL_PATH,
    load_fraud_model,
    predict_batch,
    predict_single_probability,
    validate_batch_dataframe,
)
from member3_interface.upi_rules import (
    FEATURE_COLUMNS,
    FRAUD_PROB_THRESHOLD,
    PAYMENT_TYPE_MAP,
    build_model_row,
    build_reasons,
    compute_verdict,
    evaluate_rule_flags,
    generate_transaction_id,
    validate_payment_form,
)

# Neutral sample presets (no real payment app branding)
SAFE_PRESET = {
    "payer_name": "Aarav Mehta",
    "payer_upi": "aarav@okicici",
    "payee_name": "FreshMart Groceries",
    "payee_upi": "freshmart@okaxis",
    "amount": 500.0,
    "note": "Weekly groceries",
    "payment_type": "Pay merchant",
    "sender_balance": 10000.0,
    "receiver_balance": 0.0,
}

HIGH_RISK_PRESET = {
    "payer_name": "Riya Sharma",
    "payer_upi": "riya@oksbi",
    "payee_name": "Unknown Account",
    "payee_upi": "alert99@ybl",
    "amount": 250000.0,
    "note": "Account verification transfer",
    "payment_type": "Send to person",
    "sender_balance": 250000.0,
    "receiver_balance": 0.0,
}

REVIEW_PRESET = {
    "payer_name": "Kabir Verma",
    "payer_upi": "kabir@paytm",
    "payee_name": "Helpdesk Desk",
    "payee_upi": "desk24@ibl",
    "amount": 1500.0,
    "note": "KYC urgent update fee",
    "payment_type": "Pay merchant",
    "sender_balance": 12000.0,
    "receiver_balance": 0.0,
}

CUSTOM_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none;
}
.hero-banner {
    background: linear-gradient(135deg, #0F2942 0%, #134E4A 100%);
    border: 1px solid rgba(20, 184, 166, 0.40);
    border-radius: 14px;
    padding: 1.25rem 1.75rem;
    margin-bottom: 1.15rem;
}
.hero-banner h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.85rem;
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
.receipt-card {
    background-color: #162038;
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    margin-top: 0.75rem;
}
.receipt-safe {
    border: 2px solid #10B981;
}
.receipt-review {
    border: 2px solid #F59E0B;
}
.receipt-high-risk {
    border: 2px solid #EF4444;
}
.verdict-badge {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-weight: 800;
    font-size: 1.05rem;
    letter-spacing: 0.04em;
    margin-bottom: 0.65rem;
}
.badge-safe {
    background-color: rgba(16, 185, 129, 0.22);
    color: #34D399;
    border: 1px solid #10B981;
}
.badge-review {
    background-color: rgba(245, 158, 11, 0.22);
    color: #FBBF24;
    border: 1px solid #F59E0B;
}
.badge-high-risk {
    background-color: rgba(239, 68, 68, 0.22);
    color: #F87171;
    border: 1px solid #EF4444;
}
.receipt-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem 1.25rem;
    margin-top: 0.5rem;
    color: #E2E8F0;
    font-size: 0.95rem;
}
.receipt-label {
    color: #94A3B8;
    font-size: 0.82rem;
    display: block;
}
</style>
"""


def init_form_state() -> None:
    """Initialize session state keys for Check Payment inputs."""
    defaults = {
        "cp_payer_name": SAFE_PRESET["payer_name"],
        "cp_payer_upi": SAFE_PRESET["payer_upi"],
        "cp_payee_name": SAFE_PRESET["payee_name"],
        "cp_payee_upi": SAFE_PRESET["payee_upi"],
        "cp_amount": SAFE_PRESET["amount"],
        "cp_note": SAFE_PRESET["note"],
        "cp_payment_type": SAFE_PRESET["payment_type"],
        "cp_sender_balance": SAFE_PRESET["sender_balance"],
        "cp_receiver_balance": SAFE_PRESET["receiver_balance"],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset: dict) -> None:
    """Populate Check Payment widgets from a preset dict."""
    st.session_state["cp_payer_name"] = preset["payer_name"]
    st.session_state["cp_payer_upi"] = preset["payer_upi"]
    st.session_state["cp_payee_name"] = preset["payee_name"]
    st.session_state["cp_payee_upi"] = preset["payee_upi"]
    st.session_state["cp_amount"] = float(preset["amount"])
    st.session_state["cp_note"] = preset["note"]
    st.session_state["cp_payment_type"] = preset["payment_type"]
    st.session_state["cp_sender_balance"] = float(preset["sender_balance"])
    st.session_state["cp_receiver_balance"] = float(preset["receiver_balance"])


def build_probability_gauge(fraud_prob: float, verdict: str) -> go.Figure:
    """Create Plotly gauge for ML fraud probability."""
    pct = round(float(fraud_prob) * 100.0, 2)
    if verdict == "HIGH RISK":
        bar_color = "#EF4444"
    elif verdict == "REVIEW":
        bar_color = "#F59E0B"
    else:
        bar_color = "#14B8A6"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"color": "#F0F4F8", "size": 32}},
            title={"text": "ML Fraud Probability", "font": {"color": "#CBD5E1", "size": 14}},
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
                    "value": FRAUD_PROB_THRESHOLD * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F0F4F8"},
    )
    return fig


def render_receipt_card(
    payer_name: str,
    payer_upi: str,
    payee_name: str,
    payee_upi: str,
    amount: float,
    transaction_id: str,
    timestamp: str,
    verdict: str,
    ml_prob: float,
    reasons: list[str],
) -> None:
    """Render receipt-style verdict card, Plotly gauge, and risk reasons."""
    border_cls = {
        "SAFE": "receipt-safe",
        "REVIEW": "receipt-review",
        "HIGH RISK": "receipt-high-risk",
    }[verdict]
    badge_cls = {
        "SAFE": "badge-safe",
        "REVIEW": "badge-review",
        "HIGH RISK": "badge-high-risk",
    }[verdict]

    st.markdown(
        f"""
        <div class="receipt-card {border_cls}">
            <span class="verdict-badge {badge_cls}">{verdict}</span>
            <div class="receipt-grid">
                <div><span class="receipt-label">Paid by</span><strong>{payer_name}</strong> ({payer_upi})</div>
                <div><span class="receipt-label">Paid to</span><strong>{payee_name}</strong> ({payee_upi})</div>
                <div><span class="receipt-label">Amount</span><strong>{amount:,.2f}</strong></div>
                <div><span class="receipt-label">Transaction ID</span><code>{transaction_id}</code></div>
                <div><span class="receipt-label">Date & Time</span>{timestamp}</div>
                <div><span class="receipt-label">ML Fraud Probability</span><strong>{ml_prob * 100:.2f}%</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gauge_col, reason_col = st.columns([1.1, 1])
    with gauge_col:
        st.plotly_chart(build_probability_gauge(ml_prob, verdict), width="stretch")
    with reason_col:
        st.markdown("#### Risk Assessment Reasons")
        for reason in reasons:
            st.markdown(f"- {reason}")

    st.caption("Simulated check, not a real payment")


def render_check_payment_tab(model) -> None:
    """Render Check Payment form, validation, receipt card, and DB save."""
    init_form_state()

    p1, p2, p3 = st.columns(3)
    p1.button("Load Safe Example", on_click=apply_preset, args=(SAFE_PRESET,), width="stretch")
    p2.button("Load Drained Transfer", on_click=apply_preset, args=(HIGH_RISK_PRESET,), width="stretch")
    p3.button("Load KYC Urgent Note", on_click=apply_preset, args=(REVIEW_PRESET,), width="stretch")

    with st.container(border=True):
        with st.form("check_payment_form"):
            c1, c2 = st.columns(2)
            with c1:
                payer_name = st.text_input("Payer Name", key="cp_payer_name")
                payer_upi = st.text_input("Payer UPI ID (name@handle)", key="cp_payer_upi")
                payment_type = st.selectbox(
                    "Payment Type",
                    list(PAYMENT_TYPE_MAP.keys()),
                    key="cp_payment_type",
                )
                sender_balance = st.number_input(
                    "Sender Balance Before Payment",
                    step=100.0,
                    format="%.2f",
                    key="cp_sender_balance",
                )
            with c2:
                payee_name = st.text_input("Payee Name", key="cp_payee_name")
                payee_upi = st.text_input("Payee UPI ID (name@handle)", key="cp_payee_upi")
                amount = st.number_input("Amount", step=100.0, format="%.2f", key="cp_amount")
                receiver_balance = st.number_input(
                    "Receiver Balance (optional, default 0)",
                    step=100.0,
                    format="%.2f",
                    key="cp_receiver_balance",
                )

            note = st.text_input("Payment Note (optional)", key="cp_note")
            screenshot_file = st.file_uploader(
                "Attach Screenshot (optional, PNG/JPG — preview & archive only, no OCR)",
                type=["png", "jpg", "jpeg"],
                key="cp_screenshot",
            )
            if screenshot_file is not None:
                st.image(screenshot_file, caption="Attached Screenshot Preview", width=280)

            submitted = st.form_submit_button("Check Payment", type="primary", width="stretch")

    if not submitted:
        return

    errors, warnings = validate_payment_form(
        payer_name=payer_name,
        payer_upi=payer_upi,
        payee_name=payee_name,
        payee_upi=payee_upi,
        amount=amount,
        payment_label=payment_type,
        sender_balance=sender_balance,
        receiver_balance=receiver_balance,
    )
    for warn in warnings:
        st.warning(warn)
    if errors:
        for err in errors:
            st.error(err)
        return

    if model is None:
        st.warning(f"Trained model not found at `{MODEL_PATH}`. Run training first.")
        return

    model_row = build_model_row(payment_type, float(amount), float(sender_balance), float(receiver_balance))
    ml_prob = predict_single_probability(model, model_row)
    flags = evaluate_rule_flags(payer_upi, payee_upi, float(amount), float(sender_balance), note)
    verdict = compute_verdict(ml_prob, flags)
    reasons = build_reasons(ml_prob, model_row, flags)

    txn_id = generate_transaction_id()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    screenshot_path = save_screenshot(screenshot_file, txn_id)

    save_payment_record(
        transaction_id=txn_id,
        payer_name=payer_name,
        payer_upi=payer_upi,
        payee_name=payee_name,
        payee_upi=payee_upi,
        payment_type=payment_type,
        mapped_type=model_row["type"],
        amount=float(amount),
        note=note,
        sender_balance=float(sender_balance),
        receiver_balance=float(receiver_balance),
        fraud_probability=ml_prob,
        rule_flags=flags,
        verdict=verdict,
        screenshot_path=screenshot_path,
        timestamp=timestamp,
    )

    render_receipt_card(
        payer_name=payer_name.strip(),
        payer_upi=payer_upi.strip(),
        payee_name=payee_name.strip(),
        payee_upi=payee_upi.strip(),
        amount=float(amount),
        transaction_id=txn_id,
        timestamp=timestamp,
        verdict=verdict,
        ml_prob=ml_prob,
        reasons=reasons,
    )


def build_sample_csv_bytes() -> bytes:
    """Create a downloadable sample CSV with the 7 raw PaySim columns."""
    rows = [
        build_model_row("Pay merchant", 500.0, 10000.0, 0.0),
        build_model_row("Send to person", 250000.0, 250000.0, 0.0),
        build_model_row("Cash withdrawal", 180000.0, 180000.0, 50000.0),
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS).to_csv(index=False).encode("utf-8")


def render_bulk_check_tab(model) -> None:
    """Render CSV upload, column validation, results table, and download button."""
    st.subheader("Bulk CSV Transaction Check")
    st.download_button(
        label="Download sample CSV",
        data=build_sample_csv_bytes(),
        file_name="sample_upi_batch.csv",
        mime="text/csv",
    )

    uploaded_csv = st.file_uploader("Upload transactions CSV", type=["csv"], key="bulk_csv_uploader")
    if uploaded_csv is None:
        return

    try:
        batch_df = pd.read_csv(uploaded_csv)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    errors = validate_batch_dataframe(batch_df)
    if errors:
        for err in errors:
            st.error(err)
        return

    if model is None:
        st.warning(f"Trained model not found at `{MODEL_PATH}`.")
        return

    result_df = predict_batch(model, batch_df)
    high_risk_count = int((result_df["verdict"] == "HIGH RISK").sum())
    safe_count = len(result_df) - high_risk_count

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows Checked", f"{len(result_df):,}")
    m2.metric("SAFE", f"{safe_count:,}")
    m3.metric("HIGH RISK", f"{high_risk_count:,}")

    st.dataframe(result_df, width="stretch")
    st.download_button(
        label="Download Results CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="upi_fraudshield_results.csv",
        mime="text/csv",
    )


def render_history_tab() -> None:
    """Render SQLite payment check history with verdict filter and download."""
    st.subheader("Payment Check History")
    verdict_filter = st.selectbox("Filter by Verdict", ["All", "HIGH RISK", "REVIEW", "SAFE"])
    history_df = load_history(verdict_filter)

    if history_df.empty:
        st.info("No matching records found in history yet.")
        return

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Records Shown", f"{len(history_df):,}")
    h2.metric("HIGH RISK", f"{int((history_df['verdict'] == 'HIGH RISK').sum()):,}")
    h3.metric("REVIEW", f"{int((history_df['verdict'] == 'REVIEW').sum()):,}")
    h4.metric("SAFE", f"{int((history_df['verdict'] == 'SAFE').sum()):,}")

    st.dataframe(history_df, width="stretch")
    st.download_button(
        label="Download History CSV",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="upi_fraudshield_history.csv",
        mime="text/csv",
    )


def load_csv_safe(csv_path: Path, label: str) -> pd.DataFrame | None:
    """Read CSV safely, displaying a non-fatal warning if missing."""
    if not csv_path.exists():
        st.warning(f"Missing {label}: `{csv_path}`")
        return None
    return pd.read_csv(csv_path)


def show_image_safe(image_path: Path, caption: str) -> None:
    """Display chart safely, showing a warning if missing."""
    if not image_path.exists():
        st.warning(f"Missing chart for {caption}: `{image_path}`")
        return
    st.image(str(image_path), caption=caption, width="stretch")


def render_insights_tab() -> None:
    """Render Member 4 EDA and Member 2 model evaluation inside expanders."""
    st.subheader("Dataset & Model Insights")

    with st.expander("Exploratory Data Analysis & Dataset Summary (Member 4)", expanded=True):
        summary_df = load_csv_safe(ANALYSIS_RESULTS_DIR / "summary.csv", "dataset summary")
        if summary_df is not None and not summary_df.empty:
            row = summary_df.iloc[0]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Transactions", f"{int(row['total_transactions']):,}")
            c2.metric("Genuine", f"{int(row['genuine_count']):,}")
            c3.metric("Fraud", f"{int(row['fraud_count']):,}")
            c4.metric("Fraud %", f"{float(row['fraud_percentage']):.4f}%")

        col1, col2 = st.columns(2)
        with col1:
            show_image_safe(ANALYSIS_RESULTS_DIR / "fraud_bar_chart.png", "Class Distribution (Log Scale)")
            show_image_safe(ANALYSIS_RESULTS_DIR / "transaction_types.png", "Transactions by Type")
        with col2:
            show_image_safe(ANALYSIS_RESULTS_DIR / "fraud_pie_chart.png", "Genuine vs. Fraud Share")
            show_image_safe(ANALYSIS_RESULTS_DIR / "fraud_by_type.png", "Fraud Count by Type")

        show_image_safe(ANALYSIS_RESULTS_DIR / "amount_distribution.png", "Amount Distribution (Log Scale)")
        by_type_df = load_csv_safe(ANALYSIS_RESULTS_DIR / "fraud_by_type.csv", "fraud by type table")
        if by_type_df is not None:
            st.dataframe(by_type_df, width="stretch")

    with st.expander("Model Comparison & Evaluation Metrics (Member 2)", expanded=False):
        results_df = load_csv_safe(EVAL_RESULTS_DIR / "results.csv", "model comparison table")
        if results_df is not None and not results_df.empty:
            display_cols = [c for c in ["model", "precision", "recall", "f1", "roc_auc", "pr_auc"] if c in results_df.columns]
            st.dataframe(results_df[display_cols], width="stretch")

        e1, e2 = st.columns(2)
        with e1:
            show_image_safe(EVAL_RESULTS_DIR / "model_comparison.png", "5-Fold CV Model Comparison")
            show_image_safe(EVAL_RESULTS_DIR / "pr_curve.png", "Precision-Recall Curve")
        with e2:
            show_image_safe(EVAL_RESULTS_DIR / "confusion_matrix.png", "Confusion Matrix (Test Split)")
            show_image_safe(EVAL_RESULTS_DIR / "feature_importance.png", "Feature Importances")

        threshold_df = load_csv_safe(EVAL_RESULTS_DIR / "threshold_table.csv", "threshold table")
        if threshold_df is not None:
            st.dataframe(threshold_df, width="stretch")


def main() -> None:
    """Configure page layout, header banner, and top navigation tabs."""
    st.set_page_config(
        page_title="UPI FraudShield",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🛡️ UPI FraudShield</h1>
            <p>Simulated UPI payment screening combining ML risk scoring with domain fraud rules.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model = load_fraud_model(MODEL_PATH)
    if model is None:
        st.warning(f"Model file not found at `{MODEL_PATH}`.")

    tab_check, tab_bulk, tab_history, tab_insights = st.tabs(
        ["Check Payment", "Bulk Check", "History", "Insights"]
    )
    with tab_check:
        render_check_payment_tab(model)
    with tab_bulk:
        render_bulk_check_tab(model)
    with tab_history:
        render_history_tab()
    with tab_insights:
        render_insights_tab()


if __name__ == "__main__":
    main()
