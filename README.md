# UPI FraudShield: UPI Transaction Fraud Detection Using Machine Learning

## Objective

UPI FraudShield is an end-to-end machine learning and rule-engine prototype designed to detect suspicious digital payment transactions in real time and in batch CSV audits. It combines a trained Random Forest pipeline (with engineered balance-error features) and domain-specific UPI risk checks into a dark-themed Streamlit web application.

> **Disclaimer:** The underlying [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) dataset contains simulated mobile-money transactions rather than live banking or NPCI UPI logs, so this project is a **UPI-inspired prototype**.

---

## Features

- **Check Payment (Single Transaction Screening)**
  - Accepts payer/payee names, UPI IDs (`name@handle` regex validation with warnings for unknown handles), amount, payment note, payment type (`Send to person`, `Pay merchant`, `Cash withdrawal`), and sender/receiver balances.
  - Maps UI payment types to PaySim channels (`TRANSFER`, `PAYMENT`, `CASH_OUT`), computes post-transaction balances with `step = 1`, and runs the 7-column ML pipeline (`models/fraud_model.pkl`).
  - Evaluates domain rule flags: self-transfer (`payer == payee`), `amount > sender_balance`, `amount >= 50,000`, round amount `>= 10,000`, and suspicious note keywords (`lottery`, `prize`, `kyc`, `urgent`, `refund`, `otp`, `blocked`).
  - Produces a hybrid 3-tier verdict (`HIGH RISK` if ML probability `>= 0.5` or 2+ flags fire; `REVIEW` if 1 flag fires; otherwise `SAFE`) inside a receipt-style card with a Plotly probability gauge and plain-language reasons.
  - Supports optional PNG/JPG screenshot attachment (previewed and archived locally with the record; no OCR).
- **Bulk Check (Batch CSV Auditing)**
  - Validates uploaded CSV schemas (`step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`), predicts fraud probabilities for every row, and provides downloadable CSV results.
- **History (SQLite Audit Log)**
  - Persists single payment checks in `member3_interface/predictions.db` with verdict filtering (`All`, `HIGH RISK`, `REVIEW`, `SAFE`) and CSV export.
- **Insights (EDA & Evaluation)**
  - Displays full-dataset exploratory charts/summary from `member4_analysis/results/` and 5-fold CV model evaluation charts/tables from `member2_evaluation/results/` inside expanders.

---

## Folder Structure

```text
mlproject/
├── .streamlit/
│   └── config.toml                 # Dark-blue / teal Streamlit theme
├── dataset/                        # Local PaySim CSV (ignored by Git)
├── member1_model/
│   ├── __init__.py
│   ├── load_data.py                # Column-filtered PaySim loader & balanced sampling
│   ├── preprocessing.py            # Engineered balance features + ColumnTransformer
│   └── train.py                    # Trains & saves compressed pipeline + test split
├── member2_evaluation/
│   ├── evaluation.py               # Metrics, threshold table, PR curve, feature importance
│   ├── model_comparison.py         # 5-fold stratified CV comparison & best model export
│   └── results/                    # results.csv, threshold_table.csv, evaluation PNGs
├── member3_interface/
│   ├── __init__.py
│   ├── app.py                      # UPI FraudShield Streamlit UI
│   ├── db.py                       # SQLite persistence & screenshot storage
│   ├── model_loader.py             # Cached joblib model loader & batch validation
│   └── upi_rules.py                # UPI ID validation, rule flags & hybrid verdict
├── member4_analysis/
│   ├── data_analysis.py            # Full 6.36M-row PaySim EDA script
│   └── results/                    # summary.csv, fraud_by_type.csv, EDA PNG charts
├── models/
│   └── fraud_model.pkl             # Saved winning pipeline (0.67 MB, compress=3)
├── tests/
│   └── test_rules.py               # Pytest unit & integration tests
├── .gitignore
├── README.md
├── requirements.txt                # App runtime dependencies
├── requirements-dev.txt            # Development dependencies (pytest)
└── TEST_RESULTS.md
```

---

## Windows Setup

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install application dependencies (and optionally dev dependencies for tests):

```powershell
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

---

## How to Run

### 1. Train the Model (`member1_model`)
*(Requires `dataset/transactions.csv` locally.)*

```powershell
.venv\Scripts\python.exe member1_model\train.py
```

### 2. Run 5-Fold CV Model Comparison (`member2_evaluation`)
*(Requires `dataset/transactions.csv` and `models/test_data.pkl`.)*

```powershell
.venv\Scripts\python.exe member2_evaluation\model_comparison.py
```

### 3. Run Full-Dataset Exploratory Analysis (`member4_analysis`)
*(Requires `dataset/transactions.csv`.)*

```powershell
.venv\Scripts\python.exe member4_analysis\data_analysis.py
```

### 4. Run Unit & Integration Tests

```powershell
.venv\Scripts\python.exe -m pytest tests\test_rules.py -v
```

### 5. Launch the Streamlit App (`member3_interface`)

```powershell
.venv\Scripts\streamlit.exe run member3_interface\app.py
```

---

## Model Evaluation Results (5-Fold Stratified CV)

Evaluated on the stratified training split (`8,213` fraud + `300,000` sampled genuine rows, 80/20 train/test split) using `member2_evaluation/results/results.csv`:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.3945 ± 0.0147` | `0.9807 ± 0.0045` | `0.5625 ± 0.0149` | `0.9949 ± 0.0010` | `0.9242 ± 0.0046` |
| Decision Tree | `0.9956 ± 0.0020` | `0.9956 ± 0.0013` | `0.9956 ± 0.0008` | `0.9977 ± 0.0006` | `0.9913 ± 0.0016` |
| **Random Forest** | `0.9992 ± 0.0008` | `0.9953 ± 0.0016` | `0.9973 ± 0.0007` | `0.9992 ± 0.0004` | **`0.9982 ± 0.0005`** |
| Gradient Boosting | `0.9971 ± 0.0019` | `0.9950 ± 0.0018` | `0.9960 ± 0.0012` | `0.9994 ± 0.0003` | `0.9879 ± 0.0058` |

- **Selected Model**: **Random Forest** (highest 5-fold CV **PR-AUC: `0.9982 ± 0.0005`**).
- **Held-Out Test Split (`Random Forest`)**: Precision `0.9994`, Recall `0.9988`, F1 `0.9991`, ROC-AUC `1.0000`, PR-AUC `0.9998`.
