import numpy as np
import pandas as pd

from segmentation.config import BASELINE_CATEGORICALS, BASELINE_NUMERICALS, ID_COLUMNS
from segmentation.data import clean
from segmentation.features import (
    IQRClipper,
    add_age_group,
    baseline_features,
    build_preprocessor,
    cap_outliers_iqr,
    iqr_bounds,
)


def test_clean_drops_missing_duplicates_and_ids(raw_df):
    out = clean(raw_df)
    assert len(out) == len(raw_df) - 2  # one NaN row, one duplicate
    assert not out.isna().any().any()
    assert not set(ID_COLUMNS) & set(out.columns)
    assert out.index.equals(pd.RangeIndex(len(out)))


def test_cap_outliers_clips_to_tukey_fences():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 100.0]})
    low, high = iqr_bounds(df["x"])
    out = cap_outliers_iqr(df, ["x"])
    assert out["x"].max() == high
    assert out["x"].min() >= low
    assert df["x"].max() == 100  # input not mutated


def test_age_group_bins():
    df = pd.DataFrame({"CustomerAge": [18, 30, 40, 50, 70]})
    groups = add_age_group(df)["AgeGroup"].astype(str).tolist()
    assert groups == ["Young", "Young Adult", "Adult", "Senior", "Elderly"]


def test_iqr_clipper_uses_training_bounds():
    train = np.array([[1.0], [2.0], [3.0], [4.0]])
    clipper = IQRClipper().fit(train)
    out = clipper.transform(np.array([[1000.0], [-1000.0], [2.5]]))
    assert out[0, 0] == clipper.upper_[0]
    assert out[1, 0] == clipper.lower_[0]
    assert out[2, 0] == 2.5


def test_preprocessor_outputs_standardised_behavioural_features(raw_df):
    X = build_preprocessor().fit_transform(clean(raw_df))
    assert X.shape[1] == 4
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-9)


def test_baseline_features_match_notebook_layout(raw_df):
    X, scaler, encoders = baseline_features(clean(raw_df))
    assert list(X.columns) == BASELINE_NUMERICALS + BASELINE_CATEGORICALS
    assert set(encoders) == set(BASELINE_CATEGORICALS)
    # categoricals are integer codes, deliberately left unscaled
    assert X["Location"].max() == len(encoders["Location"].classes_) - 1
