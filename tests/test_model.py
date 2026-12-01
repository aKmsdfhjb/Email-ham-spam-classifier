"""Tests for the trained artefacts: model file, metrics and selection logic."""

from __future__ import annotations

import json

import joblib
import pytest
from sklearn.pipeline import Pipeline

import config
from src.training import build_candidates, select_best_model, split_data
from src.preprocessing import clean_dataset, load_dataset


# --------------------------------------------------------------------------- #
# Training / artefacts (run `python train.py` first — CI does this)
# --------------------------------------------------------------------------- #
def test_model_file_exists_and_loads():
    assert config.MODEL_PATH.exists(), (
        "Trained model missing — run `python train.py` before the tests."
    )
    model = joblib.load(config.MODEL_PATH)
    # Must be a pipeline (or calibrated pipeline) exposing both steps.
    if isinstance(model, Pipeline):
        assert "tfidf" in model.named_steps
        assert "clf" in model.named_steps


def test_metrics_file_valid():
    assert config.METRICS_PATH.exists()
    payload = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    assert payload["best_model_name"] in {
        "multinomial_nb",
        "logistic_regression",
        "linear_svm",
        "random_forest",
    }
    metrics = payload["final_model_metrics"]
    for key in ("accuracy", "precision", "recall", "f1", "f1_spam"):
        assert 0.0 <= metrics[key] <= 1.0, key
    cm = metrics["confusion_matrix"]
    assert len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2
    assert all(isinstance(v, int) for row in cm for v in row)
    # every candidate was actually evaluated
    assert set(payload["all_models"]) == {
        "multinomial_nb",
        "logistic_regression",
        "linear_svm",
        "random_forest",
    }
    # reported final metrics must equal the winner's candidate metrics
    winner = payload["best_model_name"]
    assert payload["all_models"][winner]["f1_spam"] == pytest.approx(
        metrics["f1_spam"]
    )


def test_data_quality_report_consistent():
    report = json.loads(config.DATA_REPORT_PATH.read_text(encoding="utf-8"))
    cleaning = report["cleaning"]
    total_drops = (
        cleaning["dropped_missing"]
        + cleaning["dropped_invalid_labels"]
        + cleaning["dropped_empty_messages"]
        + cleaning["dropped_duplicates"]
    )
    assert cleaning["rows_in"] - total_drops == cleaning["rows_out"]
    assert cleaning["rows_out"] == 5157


def test_saved_model_predicts_both_classes():
    model = joblib.load(config.MODEL_PATH)
    ham = model.predict(["Hey, are we still on for lunch?"])[0]
    spam = model.predict(
        ["WIN a FREE £1000 gift card now! Click http://scam.example to claim"]
    )[0]
    assert int(ham) == 0
    assert int(spam) == 1


# --------------------------------------------------------------------------- #
# Pipeline construction & selection logic
# --------------------------------------------------------------------------- #
def test_build_candidates_has_four_models():
    candidates = build_candidates()
    assert set(candidates) == {
        "multinomial_nb",
        "logistic_regression",
        "linear_svm",
        "random_forest",
    }
    for pipe in candidates.values():
        assert isinstance(pipe, Pipeline)
        assert "tfidf" in pipe.named_steps
        assert "clf" in pipe.named_steps


def test_candidate_pipeline_trains_on_tiny_corpus():
    """A single candidate must fit and predict on a small synthetic set."""
    pipe = build_candidates()["multinomial_nb"]
    # The production vectoriser uses min_df=2 (noise control on 5k docs);
    # a 4-document toy corpus needs min_df=1 to keep any terms at all.
    pipe.set_params(tfidf__min_df=1, tfidf__max_features=None)
    texts = [
        "free money prize claim now",
        "win a lottery cash click here",
        "hey are we still meeting tomorrow",
        "lunch at noon works for me",
    ]
    labels = [1, 1, 0, 0]
    pipe.fit(texts, labels)
    assert int(pipe.predict(["claim your free prize now"])[0]) == 1
    assert int(pipe.predict(["see you at lunch tomorrow"])[0]) == 0


def test_select_best_model_by_spam_f1():
    results = {
        "a": {"f1_spam": 0.70, "recall_spam": 0.9, "accuracy": 0.95},
        "b": {"f1_spam": 0.90, "recall_spam": 0.8, "accuracy": 0.97},
        "c": {"f1_spam": 0.85, "recall_spam": 0.99, "accuracy": 0.96},
    }
    assert select_best_model(results) == "b"
    # tie on f1 -> higher recall wins
    results["b"]["f1_spam"] = 0.85
    assert select_best_model(results) == "c"


def test_split_is_stratified_and_deterministic():
    df, _ = clean_dataset(load_dataset())
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) + len(X_test) == len(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.01  # ~12.4% spam in both
    # deterministic given the fixed random state
    X_train2, X_test2, _, _ = split_data(df)
    assert X_train.tolist() == X_train2.tolist()
    assert X_test.tolist() == X_test2.tolist()
