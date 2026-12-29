import json

import joblib
import pytest

from segmentation import classification as clf
from segmentation.config import BEHAVIOURAL_FEATURES
from segmentation.data import clean
from segmentation.features import build_preprocessor
from segmentation.pipeline import Outputs, run_baseline, run_v2
from segmentation.predict import load_bundle, predict_segments


@pytest.fixture
def outputs(tmp_path):
    return Outputs(
        models=tmp_path / "models",
        processed=tmp_path / "processed",
        reports=tmp_path / "reports",
        figures=tmp_path / "figures",
    )


def test_classifiers_learn_segments(raw_df):
    df = clean(raw_df)
    y = (df["AccountBalance"] > 6000).astype(int) + (df["TransactionAmount"] > 500).astype(int)
    X_train, X_test, y_train, y_test = clf.split(df[BEHAVIOURAL_FEATURES], y)
    models = clf.train_models(
        clf.make_pipelines(build_preprocessor(), clf.candidate_models()), X_train, y_train
    )
    metrics = clf.evaluate(models, X_test, y_test)
    assert list(metrics.columns) == ["Accuracy", "Precision", "Recall", "F1-Score"]
    assert (metrics["Accuracy"] > 0.9).all()


def test_run_v2_end_to_end(raw_df, outputs):
    report = run_v2(raw_df, outputs, tune=False, figures=True, k_range=range(2, 6))
    assert report["k"] == 3
    assert report["selected_model"] in report["classifier_metrics"]
    for path in [
        outputs.models / "segmenter.joblib",
        outputs.models / "segment_classifier.joblib",
        outputs.processed / "segments.csv",
        outputs.reports / "metrics.json",
        outputs.reports / "segment_profiles.csv",
        outputs.figures / "segments_pca.png",
        outputs.figures / "model_comparison.png",
    ]:
        assert path.exists(), path
    assert json.loads((outputs.reports / "metrics.json").read_text())["pipeline"] == "v2"

    bundle = load_bundle(outputs.models / "segment_classifier.joblib")
    scored = predict_segments(clean(raw_df).head(20), bundle)
    assert scored["SegmentName"].isin(bundle["segment_names"].values()).all()

    segmenter = joblib.load(outputs.models / "segmenter.joblib")
    assert len(segmenter.predict(clean(raw_df))) == len(clean(raw_df))


def test_predict_rejects_missing_columns(raw_df, outputs):
    run_v2(raw_df, outputs, tune=False, figures=False, k_range=range(2, 4))
    bundle = load_bundle(outputs.models / "segment_classifier.joblib")
    with pytest.raises(KeyError):
        predict_segments(raw_df.drop(columns=["CustomerAge"]), bundle)


def test_run_baseline(raw_df, outputs):
    report = run_baseline(raw_df, outputs, figures=False, k_range=range(2, 7))
    assert report["pipeline"] == "baseline"
    assert (outputs.models / "baseline" / "kmeans.joblib").exists()
