"""Project-wide constants: paths, column groups and reproducibility settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "bank_transactions.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Public CSV export of the dataset (Dicoding-modified version of the Kaggle
# "Bank Transaction Dataset for Fraud Detection").
DATA_URL = (
    "https://docs.google.com/spreadsheets/d/e/2PACX-1vTbg5WVW6W3c8SPNUGc3A3AL-AG32TPEQGpd"
    "zARfNICMsLFI0LQj0jporhsLCeVhkN5AoRsTkn08AYl/pub?output=csv"
)

RANDOM_STATE = 42

# Identifier-like columns carry no behavioural signal and are dropped.
ID_COLUMNS = ["TransactionID", "AccountID", "DeviceID", "MerchantID", "IP Address"]
DATE_COLUMNS = ["PreviousTransactionDate", "TransactionDate"]

# --- v2 (default) pipeline -------------------------------------------------
# Continuous behavioural features. LoginAttempts is excluded because it is
# constant (=1) after IQR capping; Location is excluded because 43 cities with
# ~50 rows each add noise rather than structure.
BEHAVIOURAL_FEATURES = [
    "TransactionAmount",
    "AccountBalance",
    "CustomerAge",
    "TransactionDuration",
]
PROFILE_CATEGORICALS = ["CustomerOccupation", "Channel", "TransactionType"]
K_RANGE = range(2, 11)

# --- baseline (original notebook) pipeline ---------------------------------
BASELINE_OUTLIER_COLUMNS = [
    "TransactionAmount",
    "AccountBalance",
    "TransactionDuration",
    "LoginAttempts",
]
BASELINE_CATEGORICALS = ["TransactionType", "Location", "Channel", "CustomerOccupation"]
BASELINE_NUMERICALS = [
    "TransactionAmount",
    "AccountBalance",
    "CustomerAge",
    "TransactionDuration",
    "LoginAttempts",
    "AgeGroup_encoded",
]

AGE_BINS = [0, 25, 35, 45, 55, 100]
AGE_LABELS = ["Young", "Young Adult", "Adult", "Senior", "Elderly"]

RF_PARAM_GRID = {
    "clf__n_estimators": [50, 100, 200],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_split": [2, 5, 10],
    "clf__min_samples_leaf": [1, 2, 4],
}
