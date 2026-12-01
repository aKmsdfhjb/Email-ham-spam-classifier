# Training Methodology

## One command

```bash
python train.py
```

Runtime: ~5 seconds on a laptop/CI runner. Deterministic given the fixed
seed.

## Step by step

1. **Load** — `load_dataset()` reads `email.csv` with a relative path and
   validates the schema.
2. **Audit** — counts missing values, duplicates, invalid labels; prints the
   per-value investigation (the JSON row is called out explicitly).
3. **Clean** — `clean_dataset()` → 5,157 rows; the report is printed and
   later written to `models/data_quality_report.json`.
4. **Split** — `train_test_split(..., test_size=0.2, stratify=y,
   random_state=42)` → 4,125 train / 1,032 test, identical spam rate.
5. **Compare** — for each of the four pipelines: `fit(train)` →
   `predict(test)` → full metric suite. Console output shows accuracy,
   precision, recall, F1, macro F1 and the confusion matrix per model.
6. **Select** — `select_best_model()` on spam F1 (ties: spam recall,
   accuracy).
7. **Finalise** — if the winner cannot `predict_proba`, wrap it in
   `CalibratedClassifierCV(cv=3)` and refit on the training split.
8. **Persist** — three files:
   * `models/spam_classifier.joblib` — the fitted pipeline,
   * `models/metrics.json` — timestamped metrics for all candidates + the
     final model,
   * `models/data_quality_report.json` — audit + cleaning report.

## Reproducibility controls

| Control | Where |
|---|---|
| `random_state=42` for split & estimators | `config.py` |
| fixed TF-IDF parameters | `config.py` |
| pinned dependency ranges | `requirements.txt` |
| training runs in CI before tests | `.github/workflows/tests.yml` |

## What training does *not* do

* It never modifies `email.csv`.
* It never evaluates on training data for the reported numbers.
* It never hard-codes metrics — JSON output is whatever the run produced.

## Using the outputs

```python
import joblib
model = joblib.load("models/spam_classifier.joblib")
model.predict(["free entry to win now"])     # array([1]) → spam
model.predict_proba(["free entry to win now"])  # [[p_ham, p_spam]]
```
