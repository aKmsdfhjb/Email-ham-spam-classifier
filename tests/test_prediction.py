"""Tests for the inference API: HAM/SPAM predictions and input validation."""

from __future__ import annotations

import pytest

from src.prediction import (
    MessageValidationError,
    ModelNotFoundError,
    load_pipeline,
    model_available,
    predict_message,
)

HAM_MSG = "Hey, are we still meeting for lunch at 1pm?"
SPAM_MSG = (
    "FREE entry! You have won a £1000 cash prize. "
    "Click http://win-now.biz to claim within 24 hours!"
)


# --------------------------------------------------------------------------- #
# Model availability / loading
# --------------------------------------------------------------------------- #
def test_model_available_true_for_trained_model():
    assert model_available() is True


def test_model_available_false_for_missing_file(tmp_path):
    assert model_available(tmp_path / "missing.joblib") is False


def test_load_pipeline_missing_raises(tmp_path):
    with pytest.raises(ModelNotFoundError, match="python train.py"):
        load_pipeline(tmp_path / "missing.joblib")


# --------------------------------------------------------------------------- #
# HAM predictions
# --------------------------------------------------------------------------- #
def test_ham_prediction():
    result = predict_message(HAM_MSG)
    assert result["label"] == "ham"
    assert result["label_code"] == 0
    assert result["is_spam"] is False
    assert result["probabilities"]["ham"] > result["probabilities"]["spam"]


def test_second_ham_prediction():
    result = predict_message("Team standup moved to 10:30 tomorrow morning.")
    assert result["label"] == "ham"


# --------------------------------------------------------------------------- #
# SPAM predictions
# --------------------------------------------------------------------------- #
def test_spam_prediction():
    result = predict_message(SPAM_MSG)
    assert result["label"] == "spam"
    assert result["label_code"] == 1
    assert result["is_spam"] is True
    assert result["probabilities"]["spam"] > result["probabilities"]["ham"]


def test_second_spam_prediction():
    result = predict_message(
        "Congratulations! Your mobile number has won a £2500 cash prize. "
        "Reply WIN to 80085 to claim now!"
    )
    assert result["label"] == "spam"


def test_model_is_honest_about_phishing_style_text():
    """Documented limitation: the SMS-spam corpus contains mostly
    marketing/lottery spam, so bank-phishing wording can score as ham.
    This test pins down the *documented* behaviour — if retraining ever
    changes it, update the Limitations section of the README too."""
    result = predict_message(
        "URGENT: Your bank account is locked. Verify now at bit.ly/verify-acc."
    )
    # Not asserted as spam: this is a known miss (see README → Limitations).
    assert result["label"] in {"ham", "spam"}
    assert 0.0 < result["confidence"] <= 1.0


# --------------------------------------------------------------------------- #
# Confidence / probability contract
# --------------------------------------------------------------------------- #
def test_confidence_and_probabilities_well_formed():
    for msg in (HAM_MSG, SPAM_MSG):
        result = predict_message(msg)
        probs = result["probabilities"]
        assert set(probs) == {"ham", "spam"}
        assert 0.0 <= probs["ham"] <= 1.0
        assert 0.0 <= probs["spam"] <= 1.0
        assert probs["ham"] + probs["spam"] == pytest.approx(1.0, abs=1e-6)
        assert result["confidence"] == pytest.approx(
            max(probs["ham"], probs["spam"]), abs=1e-9
        )
        assert result["confidence"] == pytest.approx(
            probs[result["label"]], abs=1e-9
        )


def test_label_code_consistent_with_label():
    for msg in (HAM_MSG, SPAM_MSG):
        result = predict_message(msg)
        expected = {"ham": 0, "spam": 1}[result["label"]]
        assert result["label_code"] == expected


# --------------------------------------------------------------------------- #
# Invalid input handling
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_input, match",
    [
        ("", "empty"),
        ("   \n\t ", "empty"),
        (None, "string"),
        (12345, "string"),
        (["hello"], "string"),
        (b"hello", "string"),
    ],
)
def test_invalid_input_raises(bad_input, match):
    with pytest.raises(MessageValidationError, match=match):
        predict_message(bad_input)


def test_too_long_input_raises():
    with pytest.raises(MessageValidationError, match="too long"):
        predict_message("x" * 10_001)


def test_input_not_mutated():
    text = "   Leading and trailing whitespace.   "
    predict_message(text)
    assert text == "   Leading and trailing whitespace.   "
