"""Dataset loading, auditing and cleaning utilities.

The original dataset (``email.csv``) ships with a handful of data-quality
problems that were discovered during the project audit:

* one malformed final row containing a JSON fragment
  (``{"mode":"full","isActive":false}``) in the ``Category`` column —
  an export/scraping artefact rather than a real class label,
* 415 exact duplicate messages,
* no missing values and no empty messages (verified by the audit).

Every function here is deterministic and side-effect free so it can be
unit-tested easily.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import pandas as pd

from config import INV_LABEL_MAP, LABEL_MAP, VALID_LABELS

__all__ = [
    "load_dataset",
    "audit_dataset",
    "investigate_labels",
    "clean_dataset",
    "encode_labels",
    "decode_label",
    "normalize_message",
]


def load_dataset(path=None) -> pd.DataFrame:
    """Load the raw dataset with a portable relative path.

    Raises:
        FileNotFoundError: if the CSV file does not exist.
    """
    from config import DATA_PATH

    csv_path = path if path is not None else DATA_PATH
    csv_path = str(csv_path)
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Expected the original 'email.csv' in the repository root."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset at '{csv_path}' is empty.") from exc

    expected = {"Category", "Message"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )
    return df[["Category", "Message"]].copy()


def audit_dataset(df: pd.DataFrame) -> Dict:
    """Return a machine-readable audit of raw data-quality issues."""
    labels = df["Category"]
    invalid_mask = ~labels.astype(str).str.strip().str.lower().isin(VALID_LABELS)
    messages = df["Message"]
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
        "n_duplicate_rows": int(df.duplicated().sum()),
        "n_empty_messages": int(
            (messages.isna() | (messages.astype(str).str.strip() == "")).sum()
        ),
        "label_counts_raw": labels.astype(str).value_counts(dropna=False).to_dict(),
        "n_invalid_label_rows": int(invalid_mask.sum()),
        "invalid_label_values": sorted(
            set(labels[invalid_mask].astype(str).unique().tolist())
        ),
    }


def investigate_labels(df: pd.DataFrame) -> Dict:
    """Investigate unexpected values in the ``Category`` column.

    Returns a dict describing every distinct raw value, whether it is a
    legitimate class, and how it should be handled.  The third value found
    in this dataset is a JSON fragment, not a class label — it must be
    dropped, never silently mapped to HAM or SPAM.
    """
    findings: List[Dict] = []
    for value, count in df["Category"].astype(str).value_counts(dropna=False).items():
        stripped = value.strip().lower()
        is_valid = stripped in VALID_LABELS
        if is_valid:
            handling = f"keep as class '{stripped}'"
        elif value.startswith("{") or value.startswith("["):
            handling = (
                "malformed non-label artefact (JSON fragment) — drop the row; "
                "it carries no semantic HAM/SPAM meaning"
            )
        else:
            handling = "unknown label — drop the row (cannot be mapped safely)"
        findings.append(
            {
                "raw_value": value,
                "count": int(count),
                "is_valid_class": bool(is_valid),
                "handling": handling,
            }
        )
    return {
        "distinct_values": len(findings),
        "findings": findings,
        "policy": (
            "Only exact 'ham'/'spam' labels (case-insensitive) are kept. "
            "Any other value indicates a corrupt row and the row is removed."
        ),
    }


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Clean and validate the raw dataset.

    Steps (in order):

    1. drop rows with a missing message or missing label,
    2. strip labels and keep only exact ``ham`` / ``spam`` values
       (this removes the malformed JSON row),
    3. normalise label casing to lower-case,
    4. drop rows with empty/whitespace-only messages,
    5. drop exact duplicate (Category, Message) rows,
    6. reset the index.

    Returns the cleaned frame plus a report of everything that happened.
    """
    report = {"rows_in": int(len(df))}

    missing_mask = df["Category"].isna() | df["Message"].isna()
    report["dropped_missing"] = int(missing_mask.sum())
    df = df.loc[~missing_mask].copy()

    df["Category"] = df["Category"].astype(str).str.strip().str.lower()
    invalid_mask = ~df["Category"].isin(VALID_LABELS)
    report["dropped_invalid_labels"] = int(invalid_mask.sum())
    report["dropped_invalid_label_values"] = sorted(
        set(df.loc[invalid_mask, "Category"].astype(str).unique().tolist())
    )
    df = df.loc[~invalid_mask].copy()

    df["Message"] = df["Message"].astype(str).str.strip()
    empty_mask = df["Message"] == ""
    report["dropped_empty_messages"] = int(empty_mask.sum())
    df = df.loc[~empty_mask].copy()

    dup_mask = df.duplicated(subset=["Category", "Message"])
    report["dropped_duplicates"] = int(dup_mask.sum())
    df = df.loc[~dup_mask].copy()

    df = df.reset_index(drop=True)
    report["rows_out"] = int(len(df))
    report["kept_label_counts"] = df["Category"].value_counts().to_dict()
    return df, report


def encode_labels(labels: Iterable[str]) -> pd.Series:
    """Map ``ham``/``spam`` strings to 0/1 consistently.

    Raises:
        ValueError: for any label outside the mapping.
    """
    series = pd.Series(list(labels), dtype=str).str.strip().str.lower()
    unknown = sorted(set(series.unique()) - set(LABEL_MAP))
    if unknown:
        raise ValueError(
            f"Unknown label(s) {unknown}; expected one of {sorted(LABEL_MAP)}."
        )
    return series.map(LABEL_MAP).astype(int)


def decode_label(code: int) -> str:
    """Map a numeric prediction back to the human-readable label."""
    try:
        return INV_LABEL_MAP[int(code)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unknown numeric label: {code!r}") from exc


def normalize_message(text: str) -> str:
    """Basic validation / normalisation of a single message.

    Raises:
        ValueError: for non-string or empty input.
    """
    if not isinstance(text, str):
        raise ValueError("Message must be a string.")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Message is empty.")
    return cleaned
