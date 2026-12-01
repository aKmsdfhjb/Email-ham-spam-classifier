"""Model candidates, training and selection.

Four classic algorithms are compared inside scikit-learn ``Pipeline``
objects (TF-IDF vectoriser + classifier) so that no test information can
leak into fitting.
"""

from __future__ import annotations

from typing import Dict, Tuple

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import (
    LABEL_MAP,
    RANDOM_STATE,
    TEST_SIZE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)
from src.evaluation import compute_metrics
from src.preprocessing import encode_labels, load_dataset, clean_dataset

__all__ = [
    "build_vectorizer",
    "build_candidates",
    "split_data",
    "train_and_evaluate",
    "select_best_model",
    "ensure_probability_support",
]


def build_vectorizer() -> TfidfVectorizer:
    """TF-IDF vectoriser shared by every candidate pipeline."""
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
    )


def build_candidates() -> Dict[str, Pipeline]:
    """Return the four candidate pipelines keyed by short name."""
    candidates: Dict[str, Pipeline] = {
        "multinomial_nb": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("clf", MultinomialNB(alpha=0.1)),
            ]
        ),
        # NOTE: spam is the minority class (~12%), so the discriminative
        # learners use class_weight="balanced" — a standard, a-priori choice
        # for imbalanced text classification, not a tuned-on-test trick.
        "logistic_regression": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    LinearSVC(
                        C=1.0,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return candidates


def split_data(df):
    """Stratified 80/20 train/test split with a fixed random state."""
    X = df["Message"]
    y = encode_labels(df["Category"])  # ham -> 0, spam -> 1
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def train_and_evaluate(
    pipeline: Pipeline, X_train, y_train, X_test, y_test
) -> Tuple[Pipeline, Dict]:
    """Fit one pipeline on the training split and score it on the test split."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    return pipeline, metrics


def select_best_model(results: Dict[str, Dict]) -> str:
    """Pick the model with the best SPAM-class F1 (ties broken by recall,
    then accuracy).  Spam detection is the point of the project, so the
    spam F1 is the primary selection metric."""
    return max(
        results,
        key=lambda name: (
            results[name]["f1_spam"],
            results[name]["recall_spam"],
            results[name]["accuracy"],
        ),
    )


def ensure_probability_support(pipeline: Pipeline) -> Pipeline:
    """Wrap the fitted pipeline in ``CalibratedClassifierCV`` when the base
    estimator cannot produce ``predict_proba`` (e.g. ``LinearSVC``).

    Calibration uses internal 3-fold CV on the training data only, so the
    held-out test set stays untouched.
    """
    if hasattr(pipeline, "predict_proba"):
        return pipeline
    calibrated = CalibratedClassifierCV(pipeline, cv=3, method="sigmoid")
    return calibrated
