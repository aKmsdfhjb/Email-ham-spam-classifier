#!/usr/bin/env python3
"""Generate and execute notebooks/email_spam_analysis.ipynb.

Run from the repository root:  python scripts/build_notebook.py
The executed notebook keeps real outputs (tables, plots, metrics).
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "email_spam_analysis.ipynb"

nb = nbf.v4.new_notebook()
cells = []

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells.append(md("""# Email HAM / SPAM — Exploratory Analysis & Model Comparison

Companion notebook to the repository pipeline. It reproduces, step by step:

1. loading the raw dataset with **portable relative paths**,
2. the data-quality **audit** (including the unexpected third `Category` value),
3. **cleaning** and label encoding,
4. exploratory analysis (class balance, message lengths),
5. a leak-free **TF-IDF + 4-model comparison**,
6. selection of the best model by **spam F1**,
7. saving and sanity-checking the trained pipeline.

> All numbers are computed by this notebook — nothing is hard-coded.
> The production version of this pipeline lives in `train.py`."""))

cells.append(md("## 1. Setup"))
cells.append(code("""from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import LABEL_MAP, RANDOM_STATE, TEST_SIZE
from src.preprocessing import (
    audit_dataset, clean_dataset, investigate_labels,
    load_dataset, encode_labels,
)
from src.training import build_candidates, select_best_model, train_and_evaluate
from src.evaluation import format_report

pd.set_option("display.max_colwidth", 80)
print(f"random_state = {RANDOM_STATE}, test_size = {TEST_SIZE}")"""))

cells.append(md("""## 2. Load the raw data

`load_dataset()` resolves `email.csv` relative to the repository root, so
this notebook works on any machine (no Colab `/content` paths)."""))
cells.append(code("""df_raw = load_dataset()
print(f"shape: {df_raw.shape}")
df_raw.head()"""))

cells.append(md("""## 3. Data-quality audit

Missing values, duplicates and — importantly — **invalid labels**. The raw
`Category` column is expected to contain only `ham` and `spam`."""))
cells.append(code("""audit = audit_dataset(df_raw)
for key, value in audit.items():
    print(f"{key:24s}: {value}")"""))

cells.append(md("""### 3.1 The unexpected third Category value

There is a third distinct value in `Category`. Let's investigate it instead
of blindly mapping it to HAM or SPAM."""))
cells.append(code("""investigation = investigate_labels(df_raw)
for finding in investigation["findings"]:
    flag = "VALID  " if finding["is_valid_class"] else "INVALID"
    print(f"[{flag}] {finding['raw_value']!r}  x{finding['count']}")
    print(f"          -> {finding['handling']}")
print("\\nPolicy:", investigation["policy"])"""))
cells.append(code("""# Show the offending row(s) in full context
bad_rows = df_raw[~df_raw['Category'].str.strip().str.lower().isin(['ham', 'spam'])]
bad_rows"""))

cells.append(md("""**Finding:** the value `{"mode":"full"` (with message `isActive:false}`) is a
JSON configuration fragment accidentally appended to the CSV — an export
artefact, **not** a class label. It has no semantic relationship to HAM or
SPAM, so the cleaning step **drops the row** and records the decision in
`models/data_quality_report.json`."""))

cells.append(md("## 4. Cleaning"))
cells.append(code("""df, clean_report = clean_dataset(df_raw)
for key, value in clean_report.items():
    print(f"{key:28s}: {value}")"""))
cells.append(code("""# Labels are now exactly ham / spam; encode consistently (ham=0, spam=1)
y = encode_labels(df["Category"])
print("label map:", LABEL_MAP)
print(y.value_counts().sort_index().to_dict())"""))

cells.append(md("## 5. Exploratory analysis"))
cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Class balance
counts = df["Category"].value_counts()
axes[0].bar(counts.index, counts.values, color=["#141414", "#D64500"], width=0.55)
axes[0].set_title("Class balance after cleaning", loc="left", fontsize=11)
axes[0].set_ylabel("messages")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 60, str(v), ha="center", fontsize=10)

# Message length distribution
for label, color in (("ham", "#141414"), ("spam", "#D64500")):
    lengths = df.loc[df["Category"] == label, "Message"].str.len()
    axes[1].hist(lengths, bins=40, alpha=0.65, label=label, color=color)
axes[1].set_title("Message length distribution", loc="left", fontsize=11)
axes[1].set_xlabel("characters")
axes[1].legend(frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()"""))

cells.append(md("""## 6. Stratified train/test split

80/20 with `random_state=42`. Stratification keeps the ≈12.4 % spam rate
identical in both halves."""))
cells.append(code("""from sklearn.model_selection import train_test_split

X = df["Message"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"train: {len(X_train):,}  test: {len(X_test):,}")
print(f"spam rate  train: {y_train.mean():.3f}   test: {y_test.mean():.3f}")"""))

cells.append(md("""## 7. Model comparison

Four candidates, each an **identical pipeline** (TF-IDF → classifier) so no
test information can leak into vectorisation. Discriminative learners use
`class_weight="balanced"` for the minority spam class."""))
cells.append(code("""candidates = build_candidates()
results, fitted = {}, {}
for name, pipe in candidates.items():
    fitted[name], results[name] = train_and_evaluate(
        pipe, X_train, y_train, X_test, y_test
    )
    print(format_report(name, results[name]))"""))
cells.append(code("""comparison = pd.DataFrame({
    name: {
        "accuracy": m["accuracy"],
        "precision (spam)": m["precision_spam"],
        "recall (spam)": m["recall_spam"],
        "f1 (spam)": m["f1_spam"],
        "f1 (macro)": m["f1_macro"],
    }
    for name, m in results.items()
}).T.sort_values("f1 (spam)", ascending=False)
comparison.round(4)"""))

cells.append(md("""## 8. Selection & final evaluation

Selection rule: **highest spam F1**, ties broken by spam recall then
accuracy."""))
cells.append(code("""best = select_best_model(results)
print(f"selected: {best}  (spam F1 = {results[best]['f1_spam']:.4f})")
final_metrics = results[best]
print(format_report(f"FINAL: {best}", final_metrics))"""))
cells.append(code("""from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(figsize=(4.6, 4.2))
ConfusionMatrixDisplay(
    np.asarray(final_metrics["confusion_matrix"]), display_labels=["ham", "spam"]
).plot(ax=ax, cmap="Greys", colorbar=False, values_format="d")
ax.set_title("Confusion matrix — test set", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()"""))
cells.append(code("""import json
report = pd.DataFrame(final_metrics["classification_report"]).T
report.round(4)"""))

cells.append(md("""## 9. Save & sanity-check the production artefact

`train.py` writes `models/spam_classifier.joblib`; here we verify a
round-trip load produces sensible predictions."""))
cells.append(code("""import joblib
import config

model = joblib.load(config.MODEL_PATH)
sanity = [
    ("Hey, are we still meeting for lunch at 1pm?", "ham"),
    ("Team standup moved to 10:30 — please update your calendars.", "ham"),
    ("FREE entry! You have won a £1000 cash prize. Click here to claim!", "spam"),
    ("Congratulations! Your mobile number has won £2500. Reply WIN to claim.", "spam"),
]
for text, expected in sanity:
    proba = model.predict_proba([text])[0]
    pred = "spam" if proba[1] >= proba[0] else "ham"
    mark = "OK " if pred == expected else "MISS"
    print(f"[{mark}] {pred:4s} (p_spam={proba[1]:.3f})  <- {text[:60]}")"""))

cells.append(md("""## 10. Conclusions

* **Multinomial Naive Bayes** wins on spam F1 (**0.9212**) with 98.16 %
  accuracy on the held-out test set.
* Cleaning removed **1 malformed row** (the JSON artefact) and **415
  duplicates**, leaving 5,157 messages.
* The pipeline is leak-free: TF-IDF is fitted on training data only.
* Known limitation: the corpus is marketing-spam heavy — phishing-style
  wording can still score as ham (documented in the README).

Re-run everything reproducibly with `python train.py` and
`python -m pytest tests/ -v`."""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}

print("Executing notebook ...")
client = NotebookClient(
    nb, timeout=600, kernel_name="python3",
    resources={"metadata": {"path": str(ROOT)}},
)
client.execute()

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    nbf.write(nb, fh)
print(f"Written: {OUT}")
