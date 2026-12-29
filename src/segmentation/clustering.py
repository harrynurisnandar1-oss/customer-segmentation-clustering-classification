"""K-Means model selection, fitting, projection and segment profiling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from segmentation.config import PROFILE_CATEGORICALS, RANDOM_STATE

# (feature, direction) -> human-readable segment name
_TRAIT_NAMES = {
    ("TransactionAmount", 1): "High-Value Spenders",
    ("TransactionAmount", -1): "Low-Value Spenders",
    ("AccountBalance", 1): "Affluent Savers",
    ("AccountBalance", -1): "Low-Balance Customers",
    ("CustomerAge", 1): "Senior Customers",
    ("CustomerAge", -1): "Young Customers",
    ("TransactionDuration", 1): "Long-Session Users",
    ("TransactionDuration", -1): "Quick Transactors",
}


def fit_kmeans(X, k: int, random_state: int = RANDOM_STATE) -> KMeans:
    """Fit K-Means with the project's fixed seed and ``n_init=10``."""
    return KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X)


def scan_k(
    X, k_range: Iterable[int], random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Fit K-Means for each ``k`` and record inertia and silhouette score."""
    rows = []
    for k in k_range:
        model = fit_kmeans(X, k, random_state)
        rows.append(
            {"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(X, model.labels_)}
        )
    return pd.DataFrame(rows).set_index("k")


def best_k_by_silhouette(scan: pd.DataFrame) -> int:
    """Return the ``k`` with the highest silhouette score."""
    return int(scan["silhouette"].idxmax())


def elbow_k(inertia: pd.Series) -> int:
    """Locate the elbow of an inertia curve (Kneedle-style).

    Normalises both axes to [0, 1] and returns the ``k`` whose point lies
    furthest below the straight line joining the first and last points. This
    is the method ``yellowbrick.KElbowVisualizer`` uses by default.
    """
    ks = np.asarray(inertia.index, dtype=float)
    ys = np.asarray(inertia.values, dtype=float)
    x_norm = (ks - ks.min()) / (ks.max() - ks.min())
    y_norm = (ys - ys.min()) / (ys.max() - ys.min())
    # For a decreasing convex curve the knee maximises (1 - x) - y.
    distance = (1 - x_norm) - y_norm
    return int(ks[int(np.argmax(distance))])


def pca_project(X, n_components: int = 2, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Project ``X`` onto its first principal components for plotting."""
    return PCA(n_components=n_components, random_state=random_state).fit_transform(X)


def name_segments(centers: pd.DataFrame) -> dict[int, str]:
    """Name each cluster after its most distinctive standardised trait.

    ``centers`` holds cluster centroids in z-score space (rows = clusters,
    columns = behavioural features). Each cluster gets the name of its largest
    absolute deviation; if that name is taken, the next-largest trait is used.
    """
    names: dict[int, str] = {}
    used: set[str] = set()
    for cluster, row in centers.iterrows():
        ranked = row.abs().sort_values(ascending=False).index
        candidates = [
            _TRAIT_NAMES.get((feat, int(np.sign(row[feat]) or 1)), f"High {feat}")
            for feat in ranked
        ]
        name = next((c for c in candidates if c not in used), f"Segment {cluster}")
        names[int(cluster)] = name
        used.add(name)
    return names


def profile_segments(
    df: pd.DataFrame,
    labels: Sequence[int],
    numeric: Sequence[str],
    categoricals: Sequence[str] = PROFILE_CATEGORICALS,
) -> pd.DataFrame:
    """Summarise each segment: size, share, numeric means and dominant categories."""
    data = df.assign(Segment=np.asarray(labels))
    grouped = data.groupby("Segment")
    profile = grouped[list(numeric)].mean().round(1)
    profile.insert(0, "Customers", grouped.size())
    profile.insert(1, "Share", (profile["Customers"] / len(data)).round(3))
    for col in categoricals:
        if col not in data.columns:
            continue
        top = grouped[col].agg(lambda s: s.value_counts().idxmax())
        share = grouped[col].agg(lambda s: s.value_counts(normalize=True).max()).round(2)
        profile[f"Top{col}"] = top + " (" + (share * 100).astype(int).astype(str) + "%)"
    return profile
