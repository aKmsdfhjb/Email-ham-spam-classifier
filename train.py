#!/usr/bin/env python3
"""Full training pipeline for the Email HAM/SPAM classifier.

Usage:
    python train.py

What it does:
    1. loads ``email.csv`` with a portable relative path,
    2. audits & cleans it (drops the malformed JSON row, duplicates, ...),
    3. performs a stratified 80/20 train/test split,
    4. compares Multinomial NB, Logistic Regression, Linear SVM and
       Random Forest inside leak-free TF-IDF pipelines,
    5. selects the best model by SPAM-class F1,
    6. calibrates probabilities if the winner cannot emit them,
    7. evaluates the final model on the held-out test set,
    8. saves the model (Joblib), metrics and data-quality report.

Nothing here is hardcoded: every number written to disk comes from an
actual fit/predict run.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib

import config
from src.evaluation import format_report
from src.preprocessing import (
    audit_dataset,
    clean_dataset,
    investigate_labels,
    load_dataset,
)
from src.training import (
    build_candidates,
    ensure_probability_support,
    select_best_model,
    split_data,
    train_and_evaluate,
)

DISPLAY_NAMES = {
    "multinomial_nb": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Support Vector Machine (LinearSVC)",
    "random_forest": "Random Forest",
}


def _json_default(obj):
    """JSON encoder for numpy scalars."""
    import numpy as np

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def run_training() -> dict:
    """Execute the whole pipeline and return the results dictionary."""
    print("=" * 70)
    print("EMAIL HAM/SPAM CLASSIFIER — TRAINING RUN")
    print("=" * 70)

    # 1. Load ----------------------------------------------------------------
    df_raw = load_dataset()
    print(f"\n[1/8] Loaded {len(df_raw):,} raw rows from {config.DATA_PATH.name}")

    # 2. Audit ---------------------------------------------------------------
    audit = audit_dataset(df_raw)
    print(f"[2/8] Audit — missing values : {audit['missing_values']}")
    print(f"       duplicates            : {audit['n_duplicate_rows']}")
    print(f"       invalid label rows    : {audit['n_invalid_label_rows']} "
          f"-> {audit['invalid_label_values']}")

    investigation = investigate_labels(df_raw)
    print("\n       Label-value investigation:")
    for finding in investigation["findings"]:
        flag = "OK " if finding["is_valid_class"] else "!! "
        print(f"       {flag} {finding['raw_value']!r} x{finding['count']} "
              f"— {finding['handling']}")

    # 3. Clean ---------------------------------------------------------------
    df_clean, clean_report = clean_dataset(df_raw)
    print(f"\n[3/8] Cleaning: {clean_report['rows_in']:,} -> "
          f"{clean_report['rows_out']:,} rows "
          f"(dropped {clean_report['dropped_missing']} missing, "
          f"{clean_report['dropped_invalid_labels']} invalid label, "
          f"{clean_report['dropped_empty_messages']} empty, "
          f"{clean_report['dropped_duplicates']} duplicates)")

    # 4. Split ---------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(df_clean)
    print(f"[4/8] Stratified split: {len(X_train):,} train / {len(X_test):,} test "
          f"(spam rate train={y_train.mean():.3f}, test={y_test.mean():.3f})")

    # 5. Compare -------------------------------------------------------------
    print("\n[5/8] Training and evaluating four candidate models ...")
    candidates = build_candidates()
    results = {}
    fitted = {}
    for name, pipeline in candidates.items():
        fitted[name], metrics = train_and_evaluate(
            pipeline, X_train, y_train, X_test, y_test
        )
        results[name] = metrics
        print(format_report(DISPLAY_NAMES[name], metrics))

    # 6. Select --------------------------------------------------------------
    best_name = select_best_model(results)
    print(f"[6/8] Best model by spam-class F1: {DISPLAY_NAMES[best_name]} "
          f"(spam F1 = {results[best_name]['f1_spam']:.4f})")

    # 7. Finalise (calibrate if needed) --------------------------------------
    final_model = ensure_probability_support(fitted[best_name])
    if final_model is not fitted[best_name]:
        print("       Winner lacks predict_proba — refitting with "
              "CalibratedClassifierCV (3-fold, training data only) ...")
        final_model.fit(X_train, y_train)
        final_pred = final_model.predict(X_test)
        final_metrics = compute_final_metrics(final_model, X_test, y_test, final_pred)
    else:
        final_metrics = results[best_name]

    print(format_report(f"FINAL MODEL: {DISPLAY_NAMES[best_name]}", final_metrics))

    # 8. Persist -------------------------------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, config.MODEL_PATH)

    payload = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model_name": best_name,
        "best_model_display_name": DISPLAY_NAMES[best_name],
        "model_file": config.MODEL_PATH.name,
        "selection_metric": "f1_spam",
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "final_model_metrics": final_metrics,
        "all_models": {
            name: {
                "display_name": DISPLAY_NAMES[name],
                "accuracy": m["accuracy"],
                "precision_spam": m["precision_spam"],
                "recall_spam": m["recall_spam"],
                "f1_spam": m["f1_spam"],
                "f1_macro": m["f1_macro"],
                "confusion_matrix": m["confusion_matrix"],
            }
            for name, m in results.items()
        },
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)

    data_report = {
        "generated_at_utc": payload["trained_at_utc"],
        "audit": audit,
        "label_investigation": investigation,
        "cleaning": clean_report,
    }
    with open(config.DATA_REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(data_report, fh, indent=2, default=_json_default)

    print(f"[7/8] Model saved   -> {config.MODEL_PATH}")
    print(f"[8/8] Metrics saved -> {config.METRICS_PATH}")
    print(f"       Data report  -> {config.DATA_REPORT_PATH}")
    print("\nDone.")
    return payload


def compute_final_metrics(model, X_test, y_test, y_pred):
    from src.evaluation import compute_metrics

    return compute_metrics(y_test, y_pred)


if __name__ == "__main__":
    try:
        run_training()
    except Exception as exc:  # pragma: no cover - surfaced to CI logs
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
