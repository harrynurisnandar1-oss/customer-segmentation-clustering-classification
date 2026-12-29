"""Feature engineering: outlier capping, age binning and preprocessors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from segmentation.config import (
    AGE_BINS,
    AGE_LABELS,
    BASELINE_CATEGORICALS,
    BASELINE_NUMERICALS,
    BASELINE_OUTLIER_COLUMNS,
    BEHAVIOURAL_FEATURES,
)


def iqr_bounds(values: pd.Series | np.ndarray, factor: float = 1.5) -> tuple[float, float]:
    """Return the Tukey fences ``(Q1 - factor*IQR, Q3 + factor*IQR)``."""
    q1, q3 = np.nanpercentile(np.asarray(values, dtype=float), [25, 75])
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def cap_outliers_iqr(
    df: pd.DataFrame, columns: Sequence[str], factor: float = 1.5
) -> pd.DataFrame:
    """Return a copy of ``df`` with ``columns`` clipped to their IQR fences."""
    out = df.copy()
    for col in columns:
        low, high = iqr_bounds(out[col], factor)
        out[col] = out[col].clip(low, high)
    return out


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Add a categorical ``AgeGroup`` column binned from ``CustomerAge``."""
    out = df.copy()
    out["AgeGroup"] = pd.cut(out["CustomerAge"], bins=AGE_BINS, labels=AGE_LABELS)
    return out


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip each column to IQR fences learned on the training data.

    Unlike :func:`cap_outliers_iqr`, the fences are stored at ``fit`` time so
    new customers at prediction time are clipped consistently.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):  # noqa: N803 (sklearn convention)
        arr = np.asarray(X, dtype=float)
        bounds = np.array([iqr_bounds(arr[:, j], self.factor) for j in range(arr.shape[1])])
        self.lower_, self.upper_ = bounds[:, 0], bounds[:, 1]
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):  # noqa: N803
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


def build_preprocessor(features: Sequence[str] = BEHAVIOURAL_FEATURES) -> ColumnTransformer:
    """IQR-clip then standardise the behavioural features; drop everything else."""
    numeric = Pipeline([("clip", IQRClipper()), ("scale", StandardScaler())])
    return ColumnTransformer([("num", numeric, list(features))], remainder="drop")


def baseline_features(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler, dict]:
    """Reproduce the original notebook's preprocessing.

    Caps outliers, bins ``CustomerAge``, standard-scales the numerical columns and
    label-encodes the categoricals *without scaling them*. That last step makes
    the ``Location`` code (0-42) dominate Euclidean distance, which is the flaw
    the v2 pipeline fixes. Returns the clustering matrix, the fitted scaler and
    the label encoders.
    """
    out = cap_outliers_iqr(df, BASELINE_OUTLIER_COLUMNS)
    out = add_age_group(out)
    out["AgeGroup_encoded"] = LabelEncoder().fit_transform(out["AgeGroup"])

    scaler = StandardScaler()
    out[BASELINE_NUMERICALS] = scaler.fit_transform(out[BASELINE_NUMERICALS])

    encoders = {}
    for col in BASELINE_CATEGORICALS:
        encoders[col] = LabelEncoder().fit(out[col])
        out[col] = encoders[col].transform(out[col])

    return out[BASELINE_NUMERICALS + BASELINE_CATEGORICALS], scaler, encoders
