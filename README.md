# Email HAM / SPAM Classifier

[![Tests](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A complete, reproducible machine-learning project that classifies email/SMS
text as **HAM** (legitimate) or **SPAM** (unwanted). It includes an audited
dataset-cleaning pipeline, a four-algorithm model comparison, a trained model
saved with Joblib, a Streamlit web application, a CLI predictor, an
automated test suite with GitHub Actions CI, and a Swiss-editorial portfolio
website.

> **Repository:** [github.com/aKmsdfhjb/Email-ham-spam-classifier](https://github.com/aKmsdfhjb/Email-ham-spam-classifier)
> **Portfolio site (GitHub Pages):** `https://akmsdfhjb.github.io/Email-ham-spam-classifier/`
> — the deploy workflow is ready; see §14 for the one-time Pages enablement
> step that only the repository owner can perform.

---

## 1. Introduction

Spam filtering is one of the oldest supervised-learning problems in NLP. This
project walks the full machine-learning lifecycle on a public SMS/email
corpus:

* audit and repair a raw CSV (including a malformed third label value),
* build leak-free scikit-learn `Pipeline` objects (TF-IDF → classifier),
* compare **Multinomial Naive Bayes**, **Logistic Regression**,
  **Linear SVM** and **Random Forest** on identical splits,
* select the best model by **spam-class F1-score**,
* serve it through a Streamlit app and a command-line tool.

Every number in this README was produced by `python train.py` and is stored
in [`models/metrics.json`](models/metrics.json) — no metric is fabricated.

## 2. Problem statement

Inbox owners want legitimate messages delivered and unsolicited ones
filtered — without losing real mail. Hand-written rules age badly because
spammers constantly adapt wording. The task here is a binary text
classification problem:

> Given a raw message string, predict `ham` or `spam`, and report a
> confidence figure the user can understand.

Success is measured less by raw accuracy than by **how much real spam is
caught (recall)** and **how trustworthy a "spam" verdict is (precision)** —
hence the spam-class F1-score as the selection metric.

## 3. Features

**Machine learning**

* Portable, relative-path dataset loading (no Colab/`/content` paths)
* Automated data audit: missing values, duplicates, invalid labels, empties
* Explicit investigation of the unexpected third `Category` value
* Stratified 80/20 split with a fixed random state
* TF-IDF (unigrams + bigrams) fitted *inside* the pipeline — no leakage
* Four algorithms compared on the same split with a full metric suite
* Best model serialised with Joblib (`models/spam_classifier.joblib`)
* Machine-readable metrics + data-quality reports as JSON

**Application**

* Streamlit UI: large input, classify button, verdict card with confidence
  and class probabilities, plain-language explanation, example messages,
  per-session history, clear/reset, loading state, responsive layout
* Graceful degradation: if no trained model exists the app shows setup
  instructions instead of inventing predictions
* CLI predictor: `python predict.py "message"`

**Engineering**

* 39 automated tests (data cleaning, invalid labels, preprocessing, training,
  model loading, HAM/SPAM predictions, empty/invalid input, Streamlit startup)
* GitHub Actions CI on Python 3.10
* GitHub Pages deployment workflow for the portfolio site
* Comprehensive documentation + GitHub Wiki

## 4. Dataset description

| Property | Value |
|---|---|
| File | `email.csv` (original dataset, preserved unmodified) |
| Columns | `Category`, `Message` |
| Raw rows | 5,573 |
| Raw class counts | ham 4,825 · spam 747 · invalid 1 |
| Missing values | 0 |
| Duplicate rows | 415 |
| Clean rows | 5,157 (ham 4,516 · spam 641 ≈ 12.4 %) |

The dataset is the classic SMS-spam collection of legitimate and promotional
messages. It ships in the repository root exactly as received; cleaning
happens at load time and never mutates the file.

## 5. Dataset cleaning methodology

`src/preprocessing.py::clean_dataset` applies, in order:

1. **Drop rows with missing `Category` or `Message`.** (0 rows in this file.)
2. **Normalise labels** — trim whitespace, lower-case.
3. **Keep only exact `ham` / `spam`** — anything else is a corrupt row.
4. **Drop empty / whitespace-only messages.** (0 rows.)
5. **Drop exact duplicate (`Category`, `Message`) rows.** (415 rows.)
6. **Reset the index** and return a cleaning report.

### The unexpected third Category value

The raw `Category` column contains two legitimate values — plus **one row**
whose label is `{"mode":"full"` with message `isActive:false}`. This is a
JSON configuration fragment accidentally appended to the CSV during an
export, not a third class. Investigation options and the decision:

| Option | Verdict |
|---|---|
| Treat it as HAM | ❌ invents a label the data does not support |
| Treat it as SPAM | ❌ same problem, opposite direction |
| **Drop the malformed row** | ✅ chosen — no semantics, no valid message |

The row is dropped and recorded in
[`models/data_quality_report.json`](models/data_quality_report.json)
(`dropped_invalid_labels: 1`). Tests
(`tests/test_preprocessing.py::test_investigate_third_category_value`)
pin this behaviour down.

### Audit of the original notebook (`mail ham or spam.ipynb`)

The original Colab notebook was reviewed cell-by-cell **before** any
replacement work; it is preserved untouched at the repository root.
Findings:

| # | Issue | Disposition |
|---|---|---|
| 1 | `google.colab` drive mount + absolute `/content/email.csv` path | replaced with portable relative paths |
| 2 | `Category.map({'ham':0,'spam':1})` silently turns the malformed row into `NaN`, then later cells patch around it with `dropna` masks | replaced with explicit audit → drop-invalid-row policy |
| 3 | `train_test_split` without `stratify` or `random_state` — unbalanced, non-reproducible splits | replaced with stratified split, seed 42 |
| 4 | TF-IDF fitted outside a pipeline (leakage risk if refit carelessly) | replaced with `Pipeline` |
| 5 | `accuracy_score` never imported; `print(Accuracy),m` crashes the cell — the notebook does not run end-to-end | fixed in the new executed notebook |
| 6 | Only Random Forest compared, no precision/recall/F1 | four-model comparison with a full metric suite |

The clean, **fully executed** replacement is
[`notebooks/email_spam_analysis.ipynb`](notebooks/email_spam_analysis.ipynb)
(regenerate any time with `python scripts/build_notebook.py`).

## 6. Machine-learning workflow

```mermaid
flowchart LR
    A[email.csv<br/>5,573 raw rows] --> B[Audit<br/>missing · dupes · labels]
    B --> C[Clean<br/>drop malformed + 415 dupes]
    C --> D[5,157 rows<br/>ham 4,516 · spam 641]
    D --> E[Stratified split<br/>80/20 · seed 42]
    E --> F[Train 4,125]
    E --> G[Test 1,032]
    F --> H[TF-IDF<br/>unigrams + bigrams<br/>fitted in-pipeline]
    H --> I[Multinomial NB]
    H --> J[Logistic Regression]
    H --> K[Linear SVM]
    H --> L[Random Forest]
    I --> M[Evaluate on G<br/>accuracy · precision · recall<br/>F1 · confusion matrix]
    J --> M
    K --> M
    L --> M
    M --> N[Select best<br/>spam F1 = 92.12%<br/>Multinomial NB]
    N --> O[spam_classifier.joblib]
    O --> P[Streamlit app.py]
    O --> Q[CLI predict.py]
```

Key discipline points:

* **No leakage** — vectorisation happens inside the pipeline, so IDF weights
  are learned from training folds only.
* **Stratified split** — both halves keep the ≈12.4 % spam rate.
* **Fixed seed** (`random_state=42`) — results are reproducible.
* **Selection metric** — spam F1 (ties: spam recall, then accuracy).

## 7. Model comparison

All four models: TF-IDF → classifier, identical split, evaluated on the same
1,032-message test set.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | Confusion matrix `[[TN,FP],[FN,TP]]` |
|---|---|---|---|---|---|
| **Multinomial Naive Bayes** ✅ | **98.16 %** | **98.23 %** | 86.72 % | **92.12 %** | `[[902, 2], [17, 111]]` |
| Linear SVM (LinearSVC) | 97.77 % | 94.12 % | 87.50 % | 90.69 % | `[[897, 7], [16, 112]]` |
| Random Forest | 97.77 % | 96.46 % | 85.16 % | 90.46 % | `[[900, 4], [19, 109]]` |
| Logistic Regression | 97.48 % | 90.48 % | **89.06 %** | 89.76 % | `[[892, 12], [14, 114]]` |

* The discriminative learners use `class_weight="balanced"` — a standard,
  a-priori choice for a 12 % positive class, not tuned on the test set.
* **Winner: Multinomial Naive Bayes** — highest spam F1 (92.12 %) with the
  best precision (98.23 %) and only 2 false positives.
* Logistic Regression catches the most spam but floods more ham with false
  positives (12), which is why F1 — not recall alone — decides.

## 8. Verified performance metrics

Final model (`Multinomial Naive Bayes`) on the held-out test set
(n = 1,032: 904 ham, 128 spam):

| Metric | Value |
|---|---|
| Accuracy | **98.16 %** |
| Spam precision | **98.23 %** |
| Spam recall | **86.72 %** |
| Spam F1-score | **92.12 %** |
| Ham precision / recall / F1 | 98.15 % / 99.78 % / 98.96 % |
| Macro F1 | 95.54 % |
| Confusion matrix | `[[902, 2], [17, 111]]` |

**Confusion matrix reading:** of 128 real spam messages, 111 were caught and
17 missed; of 904 legitimate messages, only 2 were wrongly flagged.

Source of truth: [`models/metrics.json`](models/metrics.json) (written by
`python train.py`, asserted by `tests/test_model.py`).

## 9. Architecture

```mermaid
flowchart TB
    subgraph Training["Training — python train.py"]
        A1[email.csv] --> A2[preprocessing.py<br/>audit · clean · encode]
        A2 --> A3[training.py<br/>stratified split · TF-IDF pipelines]
        A3 --> A4[evaluation.py<br/>accuracy · P/R/F1 · confusion matrix]
        A4 --> A5{Best spam F1?}
        A5 --> A6["models/spam_classifier.joblib<br/>models/metrics.json"]
    end
    subgraph Inference["Inference"]
        B1[app.py — Streamlit] --> B3[prediction.py<br/>load · validate · predict_proba]
        B2[predict.py — CLI] --> B3
        A6 --> B3
    end
    subgraph Quality["Quality"]
        C1[pytest — 39 tests] --> C2[GitHub Actions<br/>Python 3.10]
        C2 --> A6
    end
```

| Layer | Responsibility |
|---|---|
| `config.py` | Paths, seeds, label maps, TF-IDF settings |
| `src/preprocessing.py` | Load, audit, investigate, clean, encode |
| `src/training.py` | Candidates, split, train/evaluate, selection |
| `src/evaluation.py` | Metric suite + report formatting |
| `src/prediction.py` | Model loading, validation, inference |
| `train.py` / `predict.py` | CLI entry points |
| `app.py` | Streamlit web interface |

## 10. Project structure

```text
Email-ham-spam-classifier/
├── app.py                     # Streamlit web application
├── train.py                   # Full training pipeline (run me first)
├── predict.py                 # CLI predictor
├── config.py                  # Central configuration
├── email.csv                  # Original dataset (preserved)
├── mail ham or spam.ipynb     # Original Colab notebook (preserved, audited)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Loading, audit, cleaning, encoding
│   ├── training.py            # Pipelines, comparison, selection
│   ├── evaluation.py          # Metrics
│   └── prediction.py          # Inference API
├── models/
│   ├── spam_classifier.joblib # Trained pipeline (Joblib)
│   ├── metrics.json           # Verified evaluation results
│   └── data_quality_report.json
├── data/
│   └── README.md              # Dataset provenance & integrity
├── notebooks/
│   └── email_spam_analysis.ipynb   # Clean, fully executed analysis notebook
├── scripts/
│   └── build_notebook.py      # Regenerates + executes the notebook
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   ├── test_model.py
│   └── test_app.py            # Streamlit startup test
├── docs/                      # GitHub Pages site
│   ├── index.html / styles.css / script.js
│   ├── architecture.md
│   ├── screenshots/
│   ├── fonts/                 # Playfair Display (SIL OFL)
│   └── demo/                  # Demo video script
├── wiki/                      # GitHub Wiki source pages
├── .github/workflows/
│   ├── tests.yml              # CI: train + pytest on 3.10
│   └── pages.yml              # GitHub Pages deployment
├── requirements.txt
├── README.md                  # ← you are here
├── LICENSE
└── .gitignore
```

## 11. Installation

Requires **Python 3.10+**.

```bash
git clone https://github.com/aKmsdfhjb/Email-ham-spam-classifier.git
cd Email-ham-spam-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 12. Local execution

```bash
# 1. Train (writes models/spam_classifier.joblib)
python train.py

# 2. Start the web app → http://localhost:8501
streamlit run app.py

# 3. Or classify from the terminal
python predict.py "Hey, are we still meeting for lunch at 1pm?"
python predict.py --list-examples
```

If `models/spam_classifier.joblib` is missing, both the app and the CLI show
setup instructions instead of returning fabricated predictions.

## 13. Model training

`python train.py` executes the whole pipeline end-to-end (~5 seconds):

1. load + audit `email.csv`,
2. print the label-value investigation (including the malformed JSON row),
3. clean → 5,157 rows,
4. stratified split (4,125 / 1,032),
5. fit & evaluate all four candidates,
6. select by spam F1,
7. save `models/spam_classifier.joblib`, `models/metrics.json`,
   `models/data_quality_report.json`.

Re-running is deterministic (seed 42) — the metrics JSON will match.

## 14. Deployment

### Streamlit Community Cloud

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Point it at this repo, `Main` branch, `app.py`, Python 3.10+.
4. Add nothing to secrets — the trained model is committed, so the app boots
   immediately (`python train.py` is only needed after you change the data).

> **Status:** deployment requires signing in to Streamlit Community Cloud
> with a GitHub account, so this README does not claim a live app URL until
> one exists. The instructions above are the complete procedure.

### GitHub Pages (portfolio site)

The portfolio lives in `docs/` and is deployed by
[`.github/workflows/pages.yml`](.github/workflows/pages.yml)
(upload-pages-artifact → configure-pages → deploy-pages).

**Status — one manual step remains.** GitHub does not allow the workflow
token to create the *first* Pages site for a repository (verified: the run
fails with `Create Pages site failed … Resource not accessible by
integration`). The repository owner must enable it once:

> **Settings → Pages → Source: GitHub Actions**

After that single action, every push to `main` that touches `docs/`
republishes the site automatically at:

`https://akmsdfhjb.github.io/Email-ham-spam-classifier/`

(Then re-run the failed *Deploy GitHub Pages* workflow from the Actions tab
— no code changes needed.)

### GitHub Wiki

All 13 wiki pages are maintained as source files in [`wiki/`](wiki/)
(Home, Project Overview, Dataset Documentation, Data Preprocessing, Model
Architecture, Training Methodology, Evaluation and Results, Application
Guide, Installation Guide, Deployment Guide, Troubleshooting, Future
Improvements, References).

**Status — one manual step remains.** A wiki repository is created by
GitHub's web UI on the first page (pushing to a non-existent
`…wiki.git` returns *repository not found* — verified). To publish:

1. Open the repository on GitHub → **Wiki → Create the first page**
   (title it `Home`, paste `wiki/Home.md`, save),
2. then push the rest:

```bash
git clone https://github.com/aKmsdfhjb/Email-ham-spam-classifier.wiki.git
cp wiki/*.md <clone-dir>/
cd <clone-dir> && git add -A && git commit -m "Sync wiki pages" && git push
```

### Local static preview

```bash
python -m http.server 4173 --directory docs   # → http://localhost:4173
```

## 15. Screenshots

| | |
|---|---|
| **Landing state** | ![Landing](docs/screenshots/app-home.png) |
| **Spam verdict** | ![Spam result](docs/screenshots/app-spam.png) |
| **History** | ![History](docs/screenshots/app-history.png) |
| **Mobile** | ![Mobile](docs/screenshots/app-mobile.png) |
| **Portfolio site** | ![Portfolio](docs/screenshots/portfolio-hero.png) |

All screenshots are real captures of the running application (headless
Chromium) — not mock-ups.

**Demo video:** A recording is not currently included in the repository. Use the
platform-specific storyboard and 40–45 second capture script in
[client-kit/demo-script.md](client-kit/demo-script.md) to record the live app
and portfolio after deployment. Do not present screenshots as a live demo.

## 16. Limitations

* **Phishing-style wording can slip through.** The corpus is mostly SMS
  *marketing* spam (lotteries, prizes, recalls); a bank-verification
  phishing message scored as ham with ~63 % confidence during testing.
  Treat the model as a spam *bulk-message* filter, not a security product.
* **English only** — no handling of other languages or transliteration.
* **17 of 128 test-spam messages were missed** (86.72 % recall); ~1 in 7
  spam messages in this split got through.
* **No concept-drift handling** — spammers evolve; the model is a snapshot.
* **Multinomial Naive Bayes is over-confident** — reported probabilities
  can approach 100 % and are not strictly calibrated.
* **Session-only history** — the app keeps nothing between reloads (by
  design; nothing is stored server-side).
* This project **cannot guarantee detection of fraudulent messages** and
  must not be relied upon as a sole defence.

## 17. Future improvements

* Calibrate probabilities (Platt scaling / isotonic) for honest confidence.
* Character n-grams + hashing to catch obfuscated URLs and "fr3e" spelling.
* Transformer baseline (e.g. a small fine-tuned DistilBERT) for comparison.
* Online drift monitoring with a labelled-feedback loop.
* Threshold tuning per business cost (missed spam vs. blocked ham).
* Multilingual training data.

## 18. License & acknowledgements

* **Code:** [MIT](LICENSE).
* **Dataset:** original `email.csv` preserved from the repository's initial
  upload (classic SMS-spam collection widely used for teaching).
* **Font:** [Playfair Display](https://github.com/google/fonts/tree/main/ofl/playfairdisplay)
  by Claus Eggers Sørensen, licensed under the SIL Open Font License 1.1.
* Built with [scikit-learn](https://scikit-learn.org/),
  [pandas](https://pandas.pydata.org/),
  [Streamlit](https://streamlit.io/) and
  [pytest](https://docs.pytest.org/).

## 19. Freelance portfolio publishing kit

Platform-ready case-study copy is maintained in [client-kit/](client-kit/):

* [Fiverr portfolio project](client-kit/fiverr.md)
* [Upwork portfolio project](client-kit/upwork.md)
* [Contra case study](client-kit/contra.md)
* [Demo recording script](client-kit/demo-script.md)
* [Launch checklist](client-kit/launch-checklist.md)

**Publishing note:** this repository is currently private. Before sharing it
with prospective clients, review the launch checklist and explicitly change
repository visibility to public if you want anyone to access the code. The
GitHub Pages and Streamlit URLs must be tested and filled in only after their
first deployments succeed.

---

**Developer:** [aKmsdfhjb](https://github.com/aKmsdfhjb) ·
Issues and pull requests are welcome.
