"""Pytest unit and integration checks for UPI FraudShield rules and ML predictions."""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from member3_interface.model_loader import MODEL_PATH, load_fraud_model, predict_single_probability
from member3_interface.upi_rules import (
    build_model_row,
    compute_verdict,
    evaluate_rule_flags,
    validate_upi_id,
)


def test_upi_id_validation_known_and_unknown_handles():
    valid, warn, err = validate_upi_id("aarav@okicici")
    assert valid is True
    assert warn is None
    assert err is None

    valid_unk, warn_unk, err_unk = validate_upi_id("user@custombank")
    assert valid_unk is True
    assert warn_unk is not None and "Unknown UPI handle" in warn_unk
    assert err_unk is None

    valid_bad, _, err_bad = validate_upi_id("not-a-upi-id")
    assert valid_bad is False
    assert err_bad is not None


def test_rule_flags_and_verdict_tiers():
    # Self-transfer + amount > balance + >= 50k + round >= 10k + note keyword
    flags = evaluate_rule_flags(
        payer_upi="user@ybl",
        payee_upi="USER@ybl",
        amount=60_000.0,
        sender_balance=20_000.0,
        note="Claim your lottery prize urgent",
    )
    assert len(flags) == 5
    assert compute_verdict(0.05, flags) == "HIGH RISK"
    assert compute_verdict(0.10, ["only one flag"]) == "REVIEW"
    assert compute_verdict(0.50, []) == "HIGH RISK"
    assert compute_verdict(0.10, []) == "SAFE"


def test_payment_mapping_and_model_verdicts():
    model = load_fraud_model(MODEL_PATH)
    assert model is not None

    # 1. SAFE case: Pay merchant of 500
    safe_row = build_model_row("Pay merchant", 500.0, 10_000.0, 0.0)
    assert safe_row["type"] == "PAYMENT"
    assert safe_row["step"] == 1
    assert safe_row["newbalanceOrig"] == 9_500.0
    assert safe_row["newbalanceDest"] == 500.0
    safe_prob = predict_single_probability(model, safe_row)
    safe_flags = evaluate_rule_flags("aarav@okicici", "shop@okaxis", 500.0, 10_000.0, "Groceries")
    assert compute_verdict(safe_prob, safe_flags) == "SAFE"

    # 2. Drained TRANSFER -> HIGH RISK
    drain_row = build_model_row("Send to person", 250_000.0, 250_000.0, 0.0)
    assert drain_row["type"] == "TRANSFER"
    assert drain_row["newbalanceOrig"] == 0.0
    drain_prob = predict_single_probability(model, drain_row)
    drain_flags = evaluate_rule_flags("riya@oksbi", "alert@ybl", 250_000.0, 250_000.0, "Transfer")
    assert drain_prob >= 0.5
    assert compute_verdict(drain_prob, drain_flags) == "HIGH RISK"

    # 3. Note containing "KYC urgent" -> REVIEW (1 flag, low ML prob)
    kyc_row = build_model_row("Pay merchant", 1_500.0, 12_000.0, 0.0)
    kyc_prob = predict_single_probability(model, kyc_row)
    kyc_flags = evaluate_rule_flags("kabir@paytm", "desk@ibl", 1_500.0, 12_000.0, "KYC urgent")
    assert len(kyc_flags) == 1
    assert compute_verdict(kyc_prob, kyc_flags) == "REVIEW"
