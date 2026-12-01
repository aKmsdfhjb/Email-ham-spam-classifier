# Data Preprocessing

All preprocessing lives in `src/preprocessing.py`. It is pure
(in → out, no global state) so every step is unit-tested.

## Pipeline of steps

```mermaid
flowchart LR
    A[Raw CSV] --> B[Drop missing<br/>Category/Message]
    B --> C[Trim + lower-case<br/>labels]
    C --> D{Label in<br/>ham · spam?}
    D -- no --> X[Drop row<br/>invalid label]
    D -- yes --> E[Strip messages]
    E --> F{Empty?}
    F -- yes --> Y[Drop row]
    F -- no --> G[Drop exact<br/>duplicates]
    G --> H[Reset index<br/>+ report]
```

## Function reference

| Function | Purpose |
|---|---|
| `load_dataset(path=None)` | read CSV via relative path; validate required columns |
| `audit_dataset(df)` | counts: missing, duplicates, empties, invalid labels |
| `investigate_labels(df)` | per-value verdicts for `Category` (incl. the JSON row) |
| `clean_dataset(df)` | the six-step cleaning chain + structured report |
| `encode_labels(labels)` | `ham→0`, `spam→1`, raises on anything else |
| `decode_label(code)` | inverse mapping |
| `normalize_message(text)` | validate/strip a single message |

## Label policy

* Exact match only, case-insensitive after trimming: `ham`, `spam`.
* Anything else ⇒ the **row** is dropped. The code never maps unknown
  values to a class — silently "absorbing" corrupt rows is how label noise
  becomes model bias.
* Encoding is centralised (`config.LABEL_MAP`); training, inference and
  tests all import it, so `0`/`1` can never diverge between modules.

## Message normalisation at inference

Training and inference share the same TF-IDF settings (lower-casing,
English stop words, sublinear TF), so no extra normalisation is applied to
user input beyond:

1. type check (must be `str`),
2. `strip()`,
3. non-empty check,
4. length cap (10,000 characters — protects the UI and the model).

Violations raise `MessageValidationError`, which the app surfaces as a
friendly warning.

## Why duplicates are removed

The 415 duplicate rows are exact copies across both columns. Keeping them
would (a) inflate accuracy by letting identical messages land in both train
and test, and (b) bias the model toward the duplicated messages. Dedup
happens **before** the split for exactly that reason.

## Tests covering this module

`tests/test_preprocessing.py` — 12 tests: real-file loading, missing file,
missing columns, audit counts, third-value investigation, synthetic dirty
frame cleaning, real-file cleaning, idempotency, encoding happy/sad paths,
message validation.
