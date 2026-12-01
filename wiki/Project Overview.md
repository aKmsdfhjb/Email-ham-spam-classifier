# Project Overview

## What it is

An educational, portfolio-grade machine-learning project that classifies
email/SMS text as **HAM** (legitimate) or **SPAM** (unsolicited). It covers
the full lifecycle: data audit → cleaning → training → evaluation →
serialization → serving → testing → deployment.

## Why it exists

Spam filtering is the canonical entry point for applied NLP: the signal is
purely textual, the labels are cheap, and the failure costs are asymmetric
(missing spam hurts less than blocking real mail — but both matter). The
project demonstrates that pipeline discipline (cleaning, leakage-free
vectorisation, stratified splits, honest metrics) matters more than exotic
algorithms.

## The stack at a glance

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.10+ | ecosystem standard |
| Vectorisation | TF-IDF (1–2 grams) | strong, interpretable text features |
| Models | MNB, LogReg, LinearSVM, RF | classic, fast, comparable baselines |
| Selection | spam F1 | precision/recall balance for the minority class |
| Serialisation | Joblib | native sklearn format, one file |
| Web UI | Streamlit | minimal Python-only frontend |
| Tests | pytest + GitHub Actions | regression safety on every push |

## Repository layout (abridged)

```text
app.py · train.py · predict.py · config.py
src/          preprocessing · training · evaluation · prediction
models/       spam_classifier.joblib · metrics.json · data_quality_report.json
tests/        39 tests incl. live Streamlit startup
docs/         GitHub Pages portfolio site + screenshots
wiki/         these pages
```

## Verified headline numbers

* Clean dataset: **5,157** messages (ham 4,516 / spam 641)
* Compared: **4** algorithms on one stratified split
* Winner: **Multinomial Naive Bayes** — accuracy **98.16 %**,
  spam precision **98.23 %**, spam recall **86.72 %**, spam F1 **92.12 %**
* Test set: 1,032 messages, `[[902, 2], [17, 111]]`

## Design principles

1. **Preserve the original** — `email.csv` and the original notebook stay
   untouched in the repository.
2. **Compute, never claim** — every metric comes from a real run.
3. **Fail loudly** — missing model ⇒ instructions, not invented predictions.
4. **One source of truth** — `config.py` for paths/constants,
   `models/metrics.json` for numbers.
