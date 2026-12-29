"""Loading and cleaning the raw bank-transaction data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from segmentation.config import DATA_URL, ID_COLUMNS, RAW_DATA_PATH


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw dataset.

    Uses ``path`` if given, otherwise the bundled ``data/raw`` copy, and falls
    back to downloading from :data:`DATA_URL` when no local file exists.
    """
    source = Path(path) if path else RAW_DATA_PATH
    if source.exists():
        return pd.read_csv(source)
    if path:
        raise FileNotFoundError(source)
    return pd.read_csv(DATA_URL)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop missing values, exact duplicates and identifier columns.

    Same order as the original notebook: ``dropna`` -> ``drop_duplicates`` ->
    drop ID / IP columns.
    """
    out = df.dropna().drop_duplicates()
    out = out.drop(columns=[c for c in ID_COLUMNS if c in out.columns])
    return out.reset_index(drop=True)
