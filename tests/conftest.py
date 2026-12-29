"""Shared fixtures: a small synthetic dataset shaped like the raw bank data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

CITIES = ["Houston", "Austin", "Denver", "Boston", "Miami", "Seattle"]


def make_raw(n_per_group: int = 60, seed: int = 0) -> pd.DataFrame:
    """Three well-separated behavioural groups plus IDs, NaNs and a duplicate."""
    rng = np.random.default_rng(seed)
    groups = [  # amount, balance, age, duration
        (900, 4000, 40, 120),
        (150, 1500, 24, 90),
        (200, 11000, 60, 100),
    ]
    frames = []
    for amount, balance, age, duration in groups:
        n = n_per_group
        frames.append(
            pd.DataFrame(
                {
                    "TransactionAmount": rng.normal(amount, amount * 0.08, n),
                    "AccountBalance": rng.normal(balance, balance * 0.08, n),
                    "CustomerAge": rng.normal(age, 2, n).round(),
                    "TransactionDuration": rng.normal(duration, 5, n).round(),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    df["TransactionID"] = [f"TX{i:06d}" for i in range(n)]
    df["AccountID"] = [f"AC{i % 50:05d}" for i in range(n)]
    df["DeviceID"] = "D000001"
    df["IP Address"] = "10.0.0.1"
    df["MerchantID"] = "M001"
    df["PreviousTransactionDate"] = "2023-04-11 16:29:14"
    df["TransactionDate"] = "2024-11-04 08:08:08"
    df["TransactionType"] = rng.choice(["Debit", "Credit"], n)
    df["Location"] = rng.choice(CITIES, n)
    df["Channel"] = rng.choice(["ATM", "Branch", "Online"], n)
    df["CustomerOccupation"] = rng.choice(["Doctor", "Student", "Engineer", "Retired"], n)
    df["LoginAttempts"] = 1
    df.loc[3, "TransactionAmount"] = np.nan  # one missing value
    return pd.concat([df, df.iloc[[10]]], ignore_index=True)  # one exact duplicate


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_raw()
