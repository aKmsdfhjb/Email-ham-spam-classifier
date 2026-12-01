# Future Improvements

Ordered by impact/effort for this project.

## Model quality

1. **Probability calibration** — the Naive Bayes winner is over-confident
   (probabilities near 1.0). Platt scaling or isotonic regression on a
   validation split would make the UI's confidence figures trustworthy.
2. **Character n-grams** — add `analyzer="char_wb"` features to catch
   obfuscated spellings (`fr3e`, `w1n`) and mangled URLs that word-level
   TF-IDF misses.
3. **k-fold cross-validation** — replace the single split with
   stratified 5-fold CV for confidence intervals on every metric.
4. **Threshold tuning** — choose the decision threshold from the
   precision/recall curve to encode a real-world cost of missed spam vs.
   blocked ham.
5. **Transformer baseline** — a small fine-tuned DistilBERT to quantify how
   much (if at all) a neural approach beats linear models on this corpus.

## Data

6. **Phishing-focused samples** — the current corpus under-represents
   bank/verification phishing (a known miss). Add a labelled phishing set.
7. **Deduplication audit** — review whether the 415 duplicates were
   intentional repeats; consider near-duplicate (MinHash) removal.
8. **Drift monitoring** — periodic re-labelling of incoming messages and a
   scheduled retrain.

## Product

9. **Confidence calibration UI** — show "low confidence" warnings when
   P(spam) sits near the threshold.
10. **Batch mode** — classify a CSV column and export results.
11. **Multi-language support** — stop-word/vocabulary handling per
    language or a multilingual encoder.
12. **Feedback button** — let users flag wrong verdicts to build a
    retraining set (with consent and privacy review).

## Engineering

13. **DVC / MLflow** — version datasets and experiment runs.
14. **Pre-commit hooks** — ruff + mypy for lint/type enforcement.
15. **Docker image** — one-command reproduction for reviewers.
16. **Load/perf test** — measure p95 latency of `predict_message`.

Contributions implementing any of the above are welcome — please open an
issue first to discuss scope.
