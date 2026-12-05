# Test Results

Verification of [models/fraud_model.pkl](models/fraud_model.pkl) and the single/batch validation and prediction logic in [member3_interface/app.py](member3_interface/app.py).

## Test Cases Summary (8/8 Passed)

| # | Case | Input | Expected Result | Actual Result | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | Normal `PAYMENT` of 500 | `step=10, type='PAYMENT', amount=500.0, oldbalanceOrg=10000.0, newbalanceOrig=9500.0, oldbalanceDest=0.0, newbalanceDest=0.0` | Validation passes; predicted `Genuine` (`fraud_probability < 0.5`) | Validation passed; `Genuine` (`fraud_probability = 0.0000` / `0.00%`) | **Pass** |
| 2 | Suspicious `TRANSFER` draining full sender balance (`oldbalanceDest = 0`) | `step=250, type='TRANSFER', amount=250000.0, oldbalanceOrg=250000.0, newbalanceOrig=0.0, oldbalanceDest=0.0, newbalanceDest=0.0` | Validation passes; predicted `Suspicious` (`fraud_probability >= 0.5`) | Validation passed; `Suspicious` (`fraud_probability = 1.0000` / `100.00%`) | **Pass** |
| 3 | Zero amount | `step=10, type='PAYMENT', amount=0.0, oldbalanceOrg=1000.0, newbalanceOrig=1000.0, oldbalanceDest=0.0, newbalanceDest=0.0` | Validation error rejecting zero `amount`; prediction blocked | Validation failed with `` `amount` must be greater than zero. ``; prediction blocked | **Pass** |
| 4 | Negative amount | `step=10, type='PAYMENT', amount=-500.0, oldbalanceOrg=1000.0, newbalanceOrig=1500.0, oldbalanceDest=0.0, newbalanceDest=0.0` | Validation error rejecting negative `amount`; prediction blocked | Validation failed with `` `amount` cannot be negative. ``; prediction blocked | **Pass** |
| 5 | Missing input | `step=10, type='PAYMENT', amount=None, oldbalanceOrg=1000.0, newbalanceOrig=500.0, oldbalanceDest=0.0, newbalanceDest=0.0` | Validation error catching missing input without crashing; prediction blocked | Validation failed with ``Missing required input for `amount`.``; prediction blocked | **Pass** |
| 6 | Very large amount | `step=300, type='TRANSFER', amount=50000000.0, oldbalanceOrg=50000000.0, newbalanceOrig=0.0, oldbalanceDest=0.0, newbalanceDest=0.0` | Handled without numeric overflow/error; valid probability and label returned | Validation passed; `Suspicious` (`fraud_probability = 0.8600` / `86.00%`) | **Pass** |
| 7 | CSV with multiple rows | 3-row CSV: `PAYMENT (500.0)`, `TRANSFER (250000.0)`, `CASH_OUT (180000.0)` with all 7 required columns | Batch validation passes; predicts all 3 rows and adds `fraud_probability` & `prediction` | Batch validation passed; Row 0: `0.0000` (`Genuine`), Row 1: `1.0000` (`Suspicious`), Row 2: `0.6200` (`Suspicious`) | **Pass** |
| 8 | CSV with a missing column | 3-row CSV missing `newbalanceDest` (`step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest`) | Batch validation error listing the missing column; prediction blocked | Batch validation failed with `Missing required columns: newbalanceDest`; prediction blocked | **Pass** |

## Fix Applied During Testing

- **Case 5 (`Missing input`)**: `validate_single_transaction` previously converted values with `float(...)` / `int(...)` before checking for `None` or `NaN` (and `render_single_prediction_tab` cast inputs before calling `validate_single_transaction`), which could raise a `TypeError` on `None` or let `NaN` bypass `< 0` and `== 0` checks. Updated `validate_single_transaction` to validate missing keys, `None`, empty strings, and `NaN`/`inf` first, and added `validate_batch_dataframe` to also reject missing/null values in uploaded CSVs.

