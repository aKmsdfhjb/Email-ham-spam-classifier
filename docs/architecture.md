# Architecture — Email HAM/SPAM Classifier

This document describes how the pieces of the project fit together. The
companion README contains the Mermaid version of these diagrams; this page
adds the reasoning behind each boundary.

## 1. Design goals

1. **Reproducibility** — one command (`python train.py`) rebuilds every
   artefact from the preserved raw CSV with a fixed random seed.
2. **No leakage** — text vectorisation lives inside the scikit-learn
   `Pipeline`, so IDF statistics are never computed on test data.
3. **Honesty** — metrics are computed, serialised and asserted; the UI never
   invents a prediction when the model file is absent.
4. **Portability** — every path is relative to `config.py`, so the project
   runs identically locally, in CI and on Streamlit Community Cloud.

## 2. Training flow

```text
email.csv
   │
   ▼
src/preprocessing.py ─── audit_dataset()      → per-issue counts
   │                    investigate_labels()  → third-value diagnosis
   │                    clean_dataset()       → 5,157 validated rows
   ▼
src/training.py::split_data()  ── stratified 80/20, seed 42
   │
   ├──────────────┬──────────────┬──────────────┐
   ▼              ▼              ▼              ▼
 Multinomial   Logistic      Linear SVM     Random Forest
    NB         Regression   (balanced)      (balanced)
   │              │              │              │
   └──────────────┴──────┬───────┴──────────────┘
                         ▼
        src/evaluation.py::compute_metrics()
        accuracy · precision · recall · F1
        confusion matrix · classification report
                         │
                         ▼
        select_best_model()  — highest spam F1
                         │
          ┌──────────────┴───────────────┐
          ▼                              ▼
 models/spam_classifier.joblib   models/metrics.json
          │                       models/data_quality_report.json
          ▼
   joblib.load()  ◄── src/prediction.py::load_pipeline()
```

### Why these boundaries?

| Module | Owns | Must not do |
|---|---|---|
| `preprocessing` | file I/O, cleaning rules, label maps | know about models |
| `training` | pipeline construction, split, selection | write files (returns objects) |
| `evaluation` | metric computation only | fit or predict on train data |
| `prediction` | serialisation format, input validation | train anything |
| `config.py` | paths, seeds, constants | contain logic |

`train.py` is the orchestrator that wires the modules together and is the
**only** place that writes artefacts.

## 3. Inference flow

```text
 user text ──► validation (type, empty, length cap 10,000)
                  │ invalid → MessageValidationError → UI warning
                  ▼
        joblib pipeline: TF-IDF → MultinomialNB
                  │
                  ▼
        predict_proba → {ham: p, spam: 1-p}
                  │
                  ▼
        {label, label_code, confidence, probabilities}
                  │
        ┌─────────┴──────────┐
        ▼                    ▼
   app.py (Streamlit)   predict.py (CLI)
```

The same `predict_message()` API backs both front-ends, so behaviour and
error handling cannot drift apart.

## 4. Web application state model

Streamlit reruns the script on every interaction. The app therefore keeps
**only** derived state in `st.session_state`:

| Key | Type | Lifetime |
|---|---|---|
| `msg_input` | str | session (bound to the text area) |
| `last_result` | dict \| None | until next classify/clear |
| `last_error` | str \| None | until next classify/clear |
| `history` | list[dict] | session only — never persisted |

Nothing is written to disk or sent anywhere: classification happens in the
app process, and history evaporates on reload.

## 5. Quality gates

```text
push / pull request
        │
        ▼
.github/workflows/tests.yml  (Python 3.10)
        ├── pip install -r requirements.txt
        ├── python train.py            ← rebuilds artefacts from scratch
        └── pytest -v                  ← 39 tests, incl. live Streamlit boot
                │
                ▼
.github/workflows/pages.yml  (main only)
        ├── upload-pages-artifact (docs/)
        └── deploy-pages  →  akmsdfhjb.github.io/Email-ham-spam-classifier
```

Tests intentionally **retrain** before asserting, so CI proves the whole
pipeline — not just a committed blob — still works in a clean environment.
