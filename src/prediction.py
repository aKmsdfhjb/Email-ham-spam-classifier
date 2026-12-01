"""Inference helpers used by both the CLI (``predict.py``) and the
Streamlit application (``app.py``)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict

from config import INV_LABEL_MAP, LABEL_MAP, MAX_MESSAGE_LENGTH, MODEL_PATH

__all__ = [
    "ModelNotFoundError",
    "MessageValidationError",
    "model_available",
    "load_pipeline",
    "predict_message",
]


class ModelNotFoundError(FileNotFoundError):
    """Raised when no trained model file exists yet."""


class MessageValidationError(ValueError):
    """Raised when the input message cannot be classified."""


def model_available(model_path=None) -> bool:
    """True when a trained model file exists at the expected location."""
    path = model_path if model_path is not None else MODEL_PATH
    return os.path.exists(str(path))


def load_pipeline(model_path=None):
    """Load (and cache) the trained scikit-learn pipeline from disk."""
    import joblib

    path = str(model_path if model_path is not None else MODEL_PATH)
    if not os.path.exists(path):
        raise ModelNotFoundError(
            f"Trained model not found at '{path}'. "
            "Train one first with:  python train.py"
        )
    return joblib.load(path)


def _predict_probabilities(pipeline, message: str) -> Dict[str, float]:
    """Return ``{'ham': p, 'spam': p}`` using ``predict_proba`` when the
    pipeline supports it, otherwise a logistic squash of the decision
    function (clearly flagged as a raw confidence score)."""
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([message])[0]
        classes = list(pipeline.classes_)
        scores = {str(c): float(p) for c, p in zip(classes, proba)}
        # Pipeline classes may be ints — map back to label names.
        named: Dict[str, float] = {}
        for key, value in scores.items():
            if key in LABEL_MAP:
                named[key] = value
            else:
                named[INV_LABEL_MAP.get(int(float(key)), key)] = value
        return named

    decision = float(pipeline.decision_function([message])[0])
    p_spam = 1.0 / (1.0 + pow(2.718281828459045, -decision))
    return {"ham": 1.0 - p_spam, "spam": p_spam}


def predict_message(text: Any, model_path=None) -> Dict[str, Any]:
    """Classify a single message.

    Args:
        text: the raw message (must be a non-empty string).
        model_path: optional override of the model location (tests).

    Returns:
        dict with keys:
        ``label`` (``"ham"``/``"spam"``), ``label_code``, ``is_spam``,
        ``confidence`` (0-1, probability of the predicted class),
        ``probabilities`` (``{"ham": .., "spam": ..}``).

    Raises:
        MessageValidationError: empty / non-string / malformed input.
        ModelNotFoundError: no trained model on disk.
    """
    if not isinstance(text, str):
        raise MessageValidationError("Message must be a string.")
    message = text.strip()
    if not message:
        raise MessageValidationError("Message is empty — please type something.")
    if len(message) > MAX_MESSAGE_LENGTH:
        raise MessageValidationError(
            f"Message is too long (max {MAX_MESSAGE_LENGTH:,} characters)."
        )

    pipeline = load_pipeline(model_path)
    probabilities = _predict_probabilities(pipeline, message)
    p_ham = probabilities.get("ham", 0.0)
    p_spam = probabilities.get("spam", 0.0)

    is_spam = p_spam >= p_ham
    label = "spam" if is_spam else "ham"
    confidence = p_spam if is_spam else p_ham

    return {
        "label": label,
        "label_code": LABEL_MAP[label],
        "is_spam": is_spam,
        "confidence": float(confidence),
        "probabilities": {"ham": float(p_ham), "spam": float(p_spam)},
    }
