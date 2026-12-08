"""UPI ID validation, payment mapping, rule flags, and verdict logic."""

from datetime import datetime, timezone
import math
import re
import uuid

FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

PAYMENT_TYPE_MAP = {
    "Send to person": "TRANSFER",
    "Pay merchant": "PAYMENT",
    "Cash withdrawal": "CASH_OUT",
}

KNOWN_HANDLES = (
    "okaxis",
    "oksbi",
    "okhdfcbank",
    "okicici",
    "ybl",
    "ibl",
    "axl",
    "paytm",
    "apl",
    "upi",
)

SUSPICIOUS_KEYWORDS = (
    "lottery",
    "prize",
    "kyc",
    "urgent",
    "refund",
    "otp",
    "blocked",
)

UPI_ID_PATTERN = re.compile(r"^[a-zA-Z0-9._-]+@[a-zA-Z0-9]+$")
FRAUD_PROB_THRESHOLD = 0.5


def validate_upi_id(upi_id: str) -> tuple[bool, str | None, str | None]:
    """Validate name@handle UPI syntax and warn if the handle is unknown.

    Returns (is_valid, warning_message, error_message).
    """
    cleaned = (upi_id or "").strip()
    if not cleaned:
        return False, None, "UPI ID cannot be empty."

    if not UPI_ID_PATTERN.match(cleaned):
        return False, None, f"Invalid UPI ID `{cleaned}` — expected `name@handle` format."

    handle = cleaned.split("@", 1)[1].lower()
    if handle not in KNOWN_HANDLES:
        return True, f"Unknown UPI handle `@{handle}` on `{cleaned}` — verify before paying.", None

    return True, None, None


def validate_payment_form(
    payer_name: str,
    payer_upi: str,
    payee_name: str,
    payee_upi: str,
    amount: float | None,
    payment_label: str,
    sender_balance: float | None,
    receiver_balance: float | None,
) -> tuple[list[str], list[str]]:
    """Validate payment form fields. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not (payer_name or "").strip():
        errors.append("Payer name is required.")
    if not (payee_name or "").strip():
        errors.append("Payee name is required.")
    if payment_label not in PAYMENT_TYPE_MAP:
        errors.append(f"Unsupported payment type: `{payment_label}`.")

    for role, upi in (("Payer", payer_upi), ("Payee", payee_upi)):
        valid, warn, err = validate_upi_id(upi)
        if not valid and err:
            errors.append(f"{role}: {err}")
        elif warn:
            warnings.append(warn)

    for label, val, allow_zero in (
        ("Amount", amount, False),
        ("Sender balance", sender_balance, True),
        ("Receiver balance", receiver_balance, True),
    ):
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            errors.append(f"{label} must be a valid finite number.")
        elif float(val) < 0:
            errors.append(f"{label} cannot be negative.")
        elif not allow_zero and float(val) == 0:
            errors.append(f"{label} must be greater than zero.")

    return errors, warnings


def build_model_row(
    payment_label: str,
    amount: float,
    sender_balance: float,
    receiver_balance: float = 0.0,
) -> dict:
    """Map UI payment fields to the exact 7 raw columns expected by the ML pipeline."""
    mapped_type = PAYMENT_TYPE_MAP[payment_label]
    amt = float(amount)
    old_org = float(sender_balance)
    old_dest = float(receiver_balance)

    new_orig = max(old_org - amt, 0.0)
    new_dest = old_dest + amt

    return {
        "step": 1,
        "type": mapped_type,
        "amount": amt,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_orig,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
    }


def evaluate_rule_flags(
    payer_upi: str,
    payee_upi: str,
    amount: float,
    sender_balance: float,
    note: str = "",
) -> list[str]:
    """Evaluate domain rule flags for a UPI payment check."""
    flags: list[str] = []
    amt = float(amount)
    bal = float(sender_balance)

    if (payer_upi or "").strip().lower() == (payee_upi or "").strip().lower() and (payer_upi or "").strip():
        flags.append("Payer and payee UPI IDs are identical (self-transfer)")

    if amt > bal:
        flags.append("Amount exceeds sender balance before payment")

    if amt >= 50_000:
        flags.append("High-value payment (amount at or above 50,000)")

    if amt >= 10_000 and math.isclose(amt % 1000.0, 0.0, abs_tol=1e-9):
        flags.append("Round amount at or above 10,000")

    note_lower = (note or "").lower()
    matched_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", note_lower)]
    if matched_keywords:
        flags.append(f"Suspicious note keyword(s): {', '.join(matched_keywords)}")

    return flags


def compute_verdict(ml_prob: float, flags: list[str]) -> str:
    """Determine final verdict tier: HIGH RISK, REVIEW, or SAFE."""
    if float(ml_prob) >= FRAUD_PROB_THRESHOLD or len(flags) >= 2:
        return "HIGH RISK"
    if len(flags) == 1:
        return "REVIEW"
    return "SAFE"


def build_reasons(ml_prob: float, model_row: dict, flags: list[str]) -> list[str]:
    """Assemble plain-language explanation list for the receipt card."""
    reasons = list(flags)
    pct = float(ml_prob) * 100.0

    if float(ml_prob) >= FRAUD_PROB_THRESHOLD:
        reasons.append(f"ML model flagged high fraud probability ({pct:.2f}%)")
    else:
        reasons.append(f"ML model scored low fraud probability ({pct:.2f}%)")

    if model_row["oldbalanceOrg"] > 0 and model_row["newbalanceOrig"] == 0:
        reasons.append("Sender balance drained to zero")
    elif not flags and float(ml_prob) < FRAUD_PROB_THRESHOLD:
        reasons.append("Sender retained a positive balance after payment")

    if model_row["oldbalanceDest"] == 0 and model_row["type"] in ("TRANSFER", "CASH_OUT"):
        reasons.append("Receiver account had zero balance before transaction")

    return reasons


def generate_transaction_id() -> str:
    """Generate a unique simulated transaction reference ID."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"UFS-{stamp}-{suffix}"
