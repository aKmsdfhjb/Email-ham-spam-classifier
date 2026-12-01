# Dataset Documentation

## Location & provenance

* **File:** `email.csv` in the repository root (original project dataset,
  preserved byte-for-byte).
* **Format:** CSV, UTF-8, header row `Category,Message`.
* **Size:** 480,163 bytes · 5,573 data rows.

| Column | Type | Meaning |
|---|---|---|
| `Category` | string | `ham` or `spam` (plus 1 corrupt value — below) |
| `Message` | string | raw message text |

## Raw composition

| Value in `Category` | Rows | Treatment |
|---|---|---|
| `ham` | 4,825 | legitimate class |
| `spam` | 747 | spam class |
| `{"mode":"full"` | 1 | **malformed row → dropped** |

Class balance (raw): 86.6 % ham / 13.4 % spam.

## The malformed third value

Row 5,573 of the file is:

```csv
{"mode":"full","isActive":false}
```

i.e. a JSON configuration fragment (likely a scraping/export tool artefact)
occupying the `Category`/`Message` columns of a final line. It is **not** a
third class. The cleaning step drops it rather than guessing a label; the
decision and evidence live in
`models/data_quality_report.json → label_investigation`.

## Quality issues found by the audit

| Issue | Count | Handling |
|---|---|---|
| Missing values | 0 | — |
| Exact duplicate rows | 415 | dropped |
| Empty messages | 0 | — |
| Invalid labels | 1 | dropped |

## After cleaning

| | Rows | Ham | Spam |
|---|---|---|---|
| Raw | 5,573 | 4,825 | 747 |
| **Clean** | **5,157** | **4,516** | **641** (12.4 %) |

## Splits

Stratified 80/20 with `random_state=42`:

| Split | Rows | Spam rate |
|---|---|---|
| Train | 4,125 | 12.4 % |
| Test | 1,032 (904 ham / 128 spam) | 12.4 % |

## Loading it yourself

```python
from src.preprocessing import load_dataset, clean_dataset, audit_dataset

df = load_dataset()
print(audit_dataset(df))          # counts of every issue
clean, report = clean_dataset(df) # 5,157 rows + full report
```
