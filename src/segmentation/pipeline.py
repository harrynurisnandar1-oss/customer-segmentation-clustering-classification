"""End-to-end training pipeline.

Usage::

    python -m segmentation.pipeline              # improved v2 pipeline (default)
    python -m segmentation.pipeline --baseline   # reproduce the original notebook
    python -m segmentation.pipeline --skip-tuning --no-figures   # fast run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from segmentation import classification as clf
from segmentation import clustering as cl
from segmentation import plots
from segmentation.config import (
    BEHAVIOURAL_FEATURES,
    DATE_COLUMNS,
    FIGURES_DIR,
    K_RANGE,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from segmentation.data import clean, load_raw
from segmentation.features import add_age_group, baseline_features, build_preprocessor


@dataclass
class Outputs:
    """Where artefacts are written (overridable for tests)."""

    models: Path = MODELS_DIR
    processed: Path = PROCESSED_DIR
    reports: Path = REPORTS_DIR
    figures: Path = FIGURES_DIR
    written: list[Path] = field(default_factory=list)

    def ensure(self) -> None:
        for p in (self.models, self.processed, self.reports, self.figures):
            p.mkdir(parents=True, exist_ok=True)


def _log(msg: str) -> None:
    print(f"[segmentation] {msg}", flush=True)


def run_v2(
    raw: pd.DataFrame,
    out: Outputs,
    k: int | None = None,
    tune: bool = True,
    figures: bool = True,
    k_range=K_RANGE,
) -> dict:
    """Cluster on scaled behavioural features, then train a segment classifier."""
    out.ensure()
    df = clean(raw)
    _log(f"clean data: {len(raw)} -> {len(df)} rows")

    preprocessor = build_preprocessor(BEHAVIOURAL_FEATURES)
    X = preprocessor.fit_transform(df)

    scan = cl.scan_k(X, k_range)
    chosen_k = k or cl.best_k_by_silhouette(scan)
    _log(f"silhouette by k: {scan['silhouette'].round(3).to_dict()} -> k = {chosen_k}")

    segmenter = Pipeline([("prep", preprocessor), ("kmeans", cl.fit_kmeans(X, chosen_k))])
    labels = segmenter.named_steps["kmeans"].labels_
    silhouette = float(silhouette_score(X, labels))

    centers_z = pd.DataFrame(
        segmenter.named_steps["kmeans"].cluster_centers_, columns=BEHAVIOURAL_FEATURES
    )
    names = cl.name_segments(centers_z)
    profile = cl.profile_segments(df, labels, BEHAVIOURAL_FEATURES)
    profile.insert(0, "Name", pd.Series(names))
    _log(f"silhouette = {silhouette:.3f}; segments: {names}")

    segments = df.assign(Segment=labels, SegmentName=[names[s] for s in labels])
    segments.to_csv(out.processed / "segments.csv", index=False)
    profile.to_csv(out.reports / "segment_profiles.csv")

    # --- classification: learn the segment boundaries from raw features ---
    X_tab, y = df[BEHAVIOURAL_FEATURES], labels
    X_train, X_test, y_train, y_test = clf.split(X_tab, y)
    models = clf.train_models(
        clf.make_pipelines(build_preprocessor(), clf.candidate_models()), X_train, y_train
    )
    cv_scores = {name: clf.cv_f1(m, X_train, y_train) for name, m in models.items()}

    best_params = None
    if tune:
        search = clf.tune_random_forest(models["Random Forest"], X_train, y_train)
        best_params = search.best_params_
        models["Random Forest (tuned)"] = search.best_estimator_
        cv_scores["Random Forest (tuned)"] = float(search.best_score_)

    metrics = clf.evaluate(models, X_test, y_test)
    metrics.insert(0, "CV F1 (train)", pd.Series(cv_scores))
    # Select on cross-validated training score, never on the test set.
    best_name = max(cv_scores, key=cv_scores.get)
    best_model = models[best_name]
    _log("classifier metrics (test set unless noted):\n" + metrics.round(4).to_string())
    _log(f"selected model (best CV F1): {best_name}")

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": BEHAVIOURAL_FEATURES,
        "segment_names": names,
        "version": "v2",
    }
    joblib.dump(segmenter, out.models / "segmenter.joblib")
    joblib.dump(bundle, out.models / "segment_classifier.joblib")

    report = {
        "pipeline": "v2",
        "rows_raw": len(raw),
        "rows_clean": len(df),
        "features": BEHAVIOURAL_FEATURES,
        "k": chosen_k,
        "silhouette": round(silhouette, 4),
        "silhouette_by_k": scan["silhouette"].round(4).to_dict(),
        "segment_names": names,
        "segment_sizes": profile["Customers"].to_dict(),
        "classifier_metrics": metrics.round(4).to_dict(orient="index"),
        "selected_model": best_name,
        "rf_best_params": best_params,
        "random_state": RANDOM_STATE,
    }
    (out.reports / "metrics.json").write_text(json.dumps(report, indent=2, default=str))

    if figures:
        plots.plot_k_scan(scan, chosen_k, out.figures / "k_selection.png")
        plots.plot_segments_2d(cl.pca_project(X), labels, names, out.figures / "segments_pca.png")
        plots.plot_segment_profiles(centers_z, names, out.figures / "segment_profiles.png")
        plots.plot_model_comparison(metrics, out.figures / "model_comparison.png")
    _log(f"artefacts written to {out.models}, {out.processed}, {out.reports}")
    return report


def run_baseline(raw: pd.DataFrame, out: Outputs, figures: bool = True, k_range=K_RANGE) -> dict:
    """Reproduce the original notebook (label-encoded, unscaled categoricals)."""
    out.ensure()
    df = clean(raw)
    X, _, _ = baseline_features(df)

    scan = cl.scan_k(X, k_range)
    k = cl.elbow_k(scan["inertia"])
    model = cl.fit_kmeans(X, k)
    silhouette = float(silhouette_score(X, model.labels_))
    _log(f"[baseline] elbow k = {k}, silhouette = {silhouette:.3f}")

    location_ranges = (
        X.assign(Cluster=model.labels_).groupby("Cluster")["Location"].agg(["min", "max"])
    )
    _log("[baseline] Location code range per cluster:\n" + location_ranges.to_string())

    X_train, X_test, y_train, y_test = clf.split(X, model.labels_)
    models = clf.train_models(clf.candidate_models(), X_train, y_train)
    metrics = clf.evaluate(models, X_test, y_test)
    _log("[baseline] classifier test metrics:\n" + metrics.round(4).to_string())

    base_dir = out.models / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, base_dir / "kmeans.joblib")
    add_age_group(df).drop(columns=DATE_COLUMNS).assign(Cluster=model.labels_).to_csv(
        out.processed / "baseline_segments.csv", index=False
    )

    report = {
        "pipeline": "baseline",
        "k": k,
        "silhouette": round(silhouette, 4),
        "location_code_range_per_cluster": location_ranges.to_dict(orient="index"),
        "classifier_metrics": metrics.round(4).to_dict(orient="index"),
    }
    (out.reports / "metrics_baseline.json").write_text(json.dumps(report, indent=2, default=str))
    if figures:
        names = {i: f"cluster {i}" for i in range(k)}
        plots.plot_segments_2d(
            cl.pca_project(X), model.labels_, names, out.figures / "baseline_clusters_pca.png"
        )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the customer segmentation pipeline.")
    parser.add_argument("--data", help="path to raw CSV (default: data/raw, else download)")
    parser.add_argument("--baseline", action="store_true", help="reproduce the original notebook")
    parser.add_argument("--k", type=int, help="force the number of clusters (v2 only)")
    parser.add_argument("--skip-tuning", action="store_true", help="skip the RF grid search")
    parser.add_argument("--no-figures", action="store_true", help="do not write PNG figures")
    args = parser.parse_args(argv)

    raw = load_raw(args.data)
    if args.baseline:
        run_baseline(raw, Outputs(), figures=not args.no_figures)
    else:
        run_v2(raw, Outputs(), k=args.k, tune=not args.skip_tuning, figures=not args.no_figures)


if __name__ == "__main__":
    main()
