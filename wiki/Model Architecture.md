# Model Architecture

## The pipeline object

Every candidate is a scikit-learn `Pipeline` with two steps:

```python
Pipeline([
    ("tfidf", TfidfVectorizer(...)),
    ("clf",   <estimator>),
])
```

Because vectorisation is a *step*, `pipeline.fit(X_train, y_train)` learns
the vocabulary and IDF weights from training data only; `predict(X_test)`
merely transforms. **No test information can leak into fitting.**

## TF-IDF configuration (`config.py`)

| Parameter | Value | Rationale |
|---|---|---|
| `lowercase` | True | case carries little spam signal |
| `stop_words` | english | drop "the/and/…" noise |
| `ngram_range` | (1, 2) | unigrams + bigrams ("free entry") |
| `max_features` | 30,000 | cap vocabulary / memory |
| `min_df` | 2 | ignore hapax terms (noise control) |
| `sublinear_tf` | True | dampen raw term-frequency scale |

≈ 30k sparse features → the trained model file is only ~384 KB.

## The four candidates

| Key | Estimator | Settings |
|---|---|---|
| `multinomial_nb` | `MultinomialNB` | `alpha=0.1` |
| `logistic_regression` | `LogisticRegression` | `max_iter=1000`, `class_weight="balanced"` |
| `linear_svm` | `LinearSVC` | `C=1.0`, `class_weight="balanced"` |
| `random_forest` | `RandomForestClassifier` | `n_estimators=200`, `class_weight="balanced"`, `n_jobs=-1` |

`class_weight="balanced"` is an a-priori choice for the ≈12 % spam class —
not tuned against the test set.

## Selection

```python
select_best_model(results)  # key = (f1_spam, recall_spam, accuracy)
```

Spam F1 first because the project's purpose is catching spam without
flooding ham; recall breaks F1 ties toward fewer missed spams; accuracy is
the final tie-break.

## Probability output

The winner (`MultinomialNB`) natively exposes `predict_proba`. Had a
decision-function-only model won (e.g. `LinearSVC`),
`ensure_probability_support()` would have wrapped it in
`CalibratedClassifierCV(cv=3)` — calibrated on training folds only, so the
held-out test set stays untouched.

## Serialisation

```python
joblib.dump(final_model, "models/spam_classifier.joblib")
model = joblib.load("models/spam_classifier.joblib")   # includes the TF-IDF step
```

One file contains the entire fitted pipeline — there is no separate
"vectorizer file" to keep in sync, which removes a classic deployment bug.
