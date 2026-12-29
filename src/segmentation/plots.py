"""Static report figures (PNG) for the README and reports/ folder."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical slots in fixed order (CVD-validated reference palette, light surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_orange", ["#1757ac", "#efefef", "#c4501b"])

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK,
    }
)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_k_scan(scan: pd.DataFrame, chosen_k: int, path: Path) -> Path:
    """Silhouette and inertia vs k as two small multiples (no dual axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, title in [
        (axes[0], "silhouette", "Silhouette score (higher is better)"),
        (axes[1], "inertia", "Inertia / distortion (elbow method)"),
    ]:
        ax.plot(scan.index, scan[col], color=SERIES[0], lw=2, marker="o", ms=6, zorder=3)
        ax.scatter([chosen_k], [scan.loc[chosen_k, col]], s=110, color=SERIES[1],
                   edgecolor="white", linewidth=2, zorder=4, label=f"chosen k = {chosen_k}")
        ax.set_title(title)
        ax.set_xlabel("number of clusters k")
        ax.set_xticks(list(scan.index))
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="best")
    return _save(fig, path)


def plot_segments_2d(coords: np.ndarray, labels, names: dict[int, str], path: Path) -> Path:
    """Scatter of customers in PCA space, one colour per segment."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = np.asarray(labels)
    for seg in sorted(names):
        mask = labels == seg
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.75, color=SERIES[seg % len(SERIES)],
                   edgecolor="white", linewidth=0.4, label=f"{seg} · {names[seg]} (n={mask.sum()})")
    ax.set_title("Customer segments projected onto the first two principal components")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), markerscale=1.8)
    return _save(fig, path)


def plot_segment_profiles(centers_z: pd.DataFrame, names: dict[int, str], path: Path) -> Path:
    """Diverging heatmap of segment centroids in standard deviations from the mean."""
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(centers_z) + 1.6))
    lim = float(np.ceil(np.abs(centers_z.values).max() * 2) / 2)
    im = ax.imshow(centers_z.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(centers_z.shape[1]), centers_z.columns)
    ax.set_yticks(range(len(centers_z)), [f"{i} · {names[i]}" for i in centers_z.index])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), v in np.ndenumerate(centers_z.values):
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9,
                color="white" if abs(v) > lim * 0.6 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("σ from overall mean", color=INK_2)
    cbar.outline.set_visible(False)
    ax.set_title("What makes each segment different (centroid z-scores)")
    return _save(fig, path)


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> Path:
    """Zero-based horizontal bars: cross-validated vs test F1 per classifier."""
    cols = [("CV F1 (train)", "5-fold CV F1 (train)"), ("F1-Score", "F1 (held-out test)")]
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(metrics) + 1.4))
    y = np.arange(len(metrics))
    h = 0.38
    for i, (col, label) in enumerate(cols):
        vals = metrics[col].values
        pos = y + (i - 0.5) * h
        ax.barh(pos, vals, h * 0.9, color=SERIES[i], label=label)
        for yy, v in zip(pos, vals, strict=True):
            ax.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, metrics.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("weighted F1 score")
    ax.grid(axis="y", visible=False)
    ax.set_title("Segment classifier comparison")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return _save(fig, path)
