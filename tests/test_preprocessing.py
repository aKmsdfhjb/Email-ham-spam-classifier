"""Tests for dataset loading, auditing, cleaning and label handling."""

from __future__ import annotations

import pandas as pd
import pytest

from config import DATA_PATH, LABEL_MAP
from src.preprocessing import (
    audit_dataset,
    clean_dataset,
    decode_label,
    encode_labels,
    investigate_labels,
    load_dataset,
    normalize_message,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def dirty_frame() -> pd.DataFrame:
    """Tiny dataset reproducing every issue found in the real CSV."""
    return pd.DataFrame(
        {
            "Category": [
                "ham",
                "spam",
                "ham",          # duplicate of row 1
                '{"mode":"full"',  # malformed JSON artefact (the real 3rd value)
                "ham",
                None,           # missing label
                "spam",
            ],
            "Message": [
                "Hello there, lunch at 12?",
                "WIN a FREE prize now!!!",
                "Hello there, lunch at 12?",
                "isActive:false}",
                "   ",          # whitespace-only message
                "orphaned message",
                "   ",          # duplicate empty after strip? distinct before strip
            ],
        }
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def test_load_dataset_real_file():
    df = load_dataset()
    assert list(df.columns) == ["Category", "Message"]
    assert len(df) == 5573  # raw, unmodified dataset
    assert DATA_PATH.exists()


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "nope.csv")


def test_load_dataset_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        load_dataset(bad)


# --------------------------------------------------------------------------- #
# Auditing & label investigation
# --------------------------------------------------------------------------- #
def test_audit_real_dataset():
    audit = audit_dataset(load_dataset())
    assert audit["n_rows"] == 5573
    assert audit["missing_values"] == {"Category": 0, "Message": 0}
    assert audit["n_duplicate_rows"] == 415
    assert audit["n_invalid_label_rows"] == 1
    assert audit["invalid_label_values"] == ['{"mode":"full"']


def test_investigate_third_category_value():
    """The unexpected third value must be diagnosed as malformed data,
    never treated as a class."""
    investigation = investigate_labels(load_dataset())
    findings = {f["raw_value"]: f for f in investigation["findings"]}
    assert findings["ham"]["is_valid_class"] is True
    assert findings["spam"]["is_valid_class"] is True
    bad = findings['{"mode":"full"']
    assert bad["is_valid_class"] is False
    assert "drop" in bad["handling"]
    assert "HAM" in investigation["policy"] or "ham" in investigation["policy"]


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def test_clean_dataset_dirty_frame(dirty_frame):
    cleaned, report = clean_dataset(dirty_frame)
    # invalid label row gone
    assert report["dropped_invalid_labels"] == 1
    assert report["dropped_invalid_label_values"] == ['{"mode":"full"']
    # missing label row gone
    assert report["dropped_missing"] == 1
    # whitespace-only messages gone
    assert report["dropped_empty_messages"] == 2
    # exact duplicate gone
    assert report["dropped_duplicates"] == 1
    # only ham/spam remain, index reset
    assert set(cleaned["Category"]) <= {"ham", "spam"}
    assert list(cleaned.columns) == ["Category", "Message"]
    assert cleaned.index.tolist() == list(range(len(cleaned)))
    assert report["rows_out"] == len(cleaned) == 2


def test_clean_real_dataset():
    cleaned, report = clean_dataset(load_dataset())
    assert report["rows_in"] == 5573
    assert report["rows_out"] == 5157
    assert report["dropped_invalid_labels"] == 1
    assert report["dropped_duplicates"] == 415
    assert report["dropped_missing"] == 0
    assert report["dropped_empty_messages"] == 0
    assert report["kept_label_counts"]["ham"] + report["kept_label_counts"]["spam"] == 5157
    assert not cleaned.duplicated().any()


def test_clean_is_idempotent():
    cleaned_once, _ = clean_dataset(load_dataset())
    cleaned_twice, report = clean_dataset(cleaned_once)
    assert report["rows_out"] == report["rows_in"]
    assert cleaned_once.equals(cleaned_twice)


# --------------------------------------------------------------------------- #
# Label encoding
# --------------------------------------------------------------------------- #
def test_encode_labels_consistent():
    encoded = encode_labels(["ham", "spam", "HAM", " Spam "])
    assert encoded.tolist() == [0, 1, 0, 1]
    assert LABEL_MAP == {"ham": 0, "spam": 1}


def test_encode_labels_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown label"):
        encode_labels(["ham", "phishing"])


def test_decode_label_roundtrip():
    assert decode_label(0) == "ham"
    assert decode_label(1) == "spam"
    with pytest.raises(ValueError):
        decode_label(7)


# --------------------------------------------------------------------------- #
# Message normalisation
# --------------------------------------------------------------------------- #
def test_normalize_message():
    assert normalize_message("  hi there  ") == "hi there"
    with pytest.raises(ValueError, match="empty"):
        normalize_message("   ")
    with pytest.raises(ValueError, match="string"):
        normalize_message(123)  # type: ignore[arg-type]
