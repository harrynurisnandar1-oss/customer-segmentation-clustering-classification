import numpy as np
import pandas as pd

from segmentation import clustering as cl
from segmentation.config import BEHAVIOURAL_FEATURES
from segmentation.data import clean
from segmentation.features import build_preprocessor


def _X(raw_df):
    return build_preprocessor().fit_transform(clean(raw_df))


def test_silhouette_recovers_three_groups(raw_df):
    scan = cl.scan_k(_X(raw_df), range(2, 7))
    assert cl.best_k_by_silhouette(scan) == 3
    assert scan["silhouette"].between(-1, 1).all()


def test_elbow_k_finds_knee():
    inertia = pd.Series([1000, 600, 200, 180, 170, 165], index=range(1, 7))
    assert cl.elbow_k(inertia) == 3


def test_fit_kmeans_is_deterministic(raw_df):
    X = _X(raw_df)
    a = cl.fit_kmeans(X, 3).labels_
    b = cl.fit_kmeans(X, 3).labels_
    np.testing.assert_array_equal(a, b)


def test_name_segments_unique_and_trait_based():
    centers = pd.DataFrame(
        [[2.0, 0, 0, 0], [0, 1.5, 0, 0], [0, 1.2, 0.1, 0], [0, 0, -1, 0]],
        columns=BEHAVIOURAL_FEATURES,
    )
    names = cl.name_segments(centers)
    assert names[0] == "High-Value Spenders"
    assert names[1] == "Affluent Savers"
    assert names[3] == "Young Customers"
    assert len(set(names.values())) == len(names)


def test_profile_sizes_sum_to_total(raw_df):
    df = clean(raw_df)
    labels = cl.fit_kmeans(_X(raw_df), 3).labels_
    profile = cl.profile_segments(df, labels, BEHAVIOURAL_FEATURES)
    assert profile["Customers"].sum() == len(df)
    assert abs(profile["Share"].sum() - 1) < 0.01
    assert "TopCustomerOccupation" in profile.columns
