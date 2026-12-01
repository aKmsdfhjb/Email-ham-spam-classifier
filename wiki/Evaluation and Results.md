# Evaluation and Results

All numbers below were produced by `python train.py` and are stored in
[`models/metrics.json`](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/blob/main/models/metrics.json).
They are asserted by `tests/test_model.py`.

## Protocol

* Stratified 80/20 split, `random_state=42`
* Train 4,125 / test **1,032** (904 ham, 128 spam)
* One evaluation pass on the held-out test set per candidate
* Positive class for binary metrics: **spam**

## Candidate comparison (test set)

| Model | Accuracy | Spam P | Spam R | Spam F1 | Confusion `[[TN,FP],[FN,TP]]` |
|---|---|---|---|---|---|
| **Multinomial Naive Bayes** ✅ | **98.16 %** | **98.23 %** | 86.72 % | **92.12 %** | `[[902, 2], [17, 111]]` |
| Linear SVM | 97.77 % | 94.12 % | 87.50 % | 90.69 % | `[[897, 7], [16, 112]]` |
| Random Forest | 97.77 % | 96.46 % | 85.16 % | 90.46 % | `[[900, 4], [19, 109]]` |
| Logistic Regression | 97.48 % | 90.48 % | **89.06 %** | 89.76 % | `[[892, 12], [14, 114]]` |

Selection metric: **spam F1** → Multinomial Naive Bayes.

## Final model — classification report

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Ham (0) | 98.15 % | 99.78 % | 98.96 % | 904 |
| Spam (1) | 98.23 % | 86.72 % | 92.12 % | 128 |
| Macro avg | 98.19 % | 93.25 % | 95.54 % | 1,032 |
| Weighted avg | 98.16 % | 98.16 % | 98.11 % | 1,032 |

## Reading the confusion matrix

```mermaid
flowchart LR
    subgraph matrix[Confusion matrix — 1,032 test messages]
        direction LR
        TN[["TN 902<br/>ham → ham"]] --- FP[["FP 2<br/>ham → spam"]]
        FN[["FN 17<br/>spam → ham"]] --- TP[["TP 111<br/>spam → spam"]]
    end
```

* **2 false positives** — 0.2 % of legitimate mail was wrongly flagged.
* **17 false negatives** — 13.3 % of spam slipped through (86.72 % recall).
* Trade-off: the model is conservative — when it says spam, it is right
  98.2 % of the time.

## Known evaluation caveats

1. **Single split** — numbers are for one fixed split; a k-fold estimate
   would give confidence intervals.
2. **Corpus domain** — SMS-style marketing spam; phishing-style messages
   (e.g. "your bank account is locked") can score as ham (~63 % confidence
   during manual testing). See README → Limitations.
3. **Over-confidence** — Naive Bayes probabilities can approach 1.0 and are
   not calibrated; the UI labels them as model probabilities.

## Reproducing

```bash
python train.py        # rewrites metrics.json — values stay identical
python -m pytest tests/test_model.py -v
```
