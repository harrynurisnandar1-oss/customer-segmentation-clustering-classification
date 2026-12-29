"""Supervised models that assign new customers to a discovered segment."""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from segmentation.config import RANDOM_STATE, RF_PARAM_GRID


def split(X, y, test_size: float = 0.3, random_state: int = RANDOM_STATE):
    """Stratified train/test split (70/30 by default)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def candidate_models(random_state: int = RANDOM_STATE) -> dict:
    """The three classifiers compared in the project."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
    }


def make_pipelines(preprocessor, models: dict) -> dict[str, Pipeline]:
    """Wrap each estimator with (a fresh copy of) the preprocessor."""
    return {
        name: Pipeline([("prep", clone(preprocessor)), ("clf", model)])
        for name, model in models.items()
    }


def train_models(models: dict, X_train, y_train) -> dict:
    """Fit every model in ``models`` in place and return the dict."""
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def score(y_true, y_pred) -> dict[str, float]:
    """Accuracy plus weighted precision / recall / F1."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def evaluate(models: dict, X_test, y_test) -> pd.DataFrame:
    """Score each fitted model on the test set (one row per model)."""
    rows = {name: score(y_test, m.predict(X_test)) for name, m in models.items()}
    return pd.DataFrame(rows).T.rename_axis("Model")


def cv_f1(model, X_train, y_train, cv: int = 5) -> float:
    """Mean 5-fold weighted F1 on the training set (used for model selection)."""
    return float(cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted").mean())


def tune_random_forest(
    pipeline: Pipeline,
    X_train,
    y_train,
    param_grid: dict = RF_PARAM_GRID,
    cv: int = 5,
    n_jobs: int = -1,
) -> GridSearchCV:
    """Grid-search a ``prep -> RandomForest`` pipeline on weighted F1."""
    search = GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_weighted", n_jobs=n_jobs)
    return search.fit(X_train, y_train)
