"""Assign customers in a CSV to a segment with the trained classifier.

Usage::

    python -m segmentation.predict --input customers.csv [--output scored.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from segmentation.config import MODELS_DIR

DEFAULT_MODEL = MODELS_DIR / "segment_classifier.joblib"


def load_bundle(path: str | Path = DEFAULT_MODEL) -> dict:
    """Load the ``{model, features, segment_names}`` bundle written by the pipeline."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"{path} is not a segment-classifier bundle")
    return bundle


def predict_segments(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Return ``df`` with ``Segment`` and ``SegmentName`` columns appended."""
    missing = [c for c in bundle["features"] if c not in df.columns]
    if missing:
        raise KeyError(f"input is missing required columns: {missing}")
    X = df[bundle["features"]]
    if X.isna().any().any():
        raise ValueError("input contains missing values in required columns")
    segments = bundle["model"].predict(X)
    names = {int(k): v for k, v in bundle["segment_names"].items()}
    return df.assign(Segment=segments, SegmentName=[names[int(s)] for s in segments])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict customer segments for a CSV file.")
    parser.add_argument("--input", required=True, help="CSV with the behavioural feature columns")
    parser.add_argument("--output", help="where to write the scored CSV (default: print summary)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="path to classifier bundle")
    args = parser.parse_args(argv)

    try:
        scored = predict_segments(pd.read_csv(args.input), load_bundle(args.model))
    except (KeyError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.output:
        scored.to_csv(args.output, index=False)
        print(f"wrote {len(scored)} rows to {args.output}")
    counts = scored.groupby(["Segment", "SegmentName"]).size().rename("Customers")
    print(counts.to_string())


if __name__ == "__main__":
    main()
