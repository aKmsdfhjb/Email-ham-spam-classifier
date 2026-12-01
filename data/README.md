# data/ — dataset provenance

The project dataset stays in the **repository root** as `email.csv`
(preserved exactly as it arrived with the original project); this folder
documents it instead of duplicating it.

## Integrity

| | |
|---|---|
| File | `../email.csv` (repository root) |
| Size | 480,163 bytes |
| Columns | `Category`, `Message` |
| Raw rows | 5,573 (incl. 1 malformed row — see below) |

## Data-quality audit (verified by `tests/test_preprocessing.py`)

* Missing values: **0**
* Exact duplicate rows: **415** → dropped at load time
* Empty messages: **0**
* Invalid label rows: **1** — the final row contains
  `{"mode":"full"` / `isActive:false}`, a JSON export artefact, not a class
  → **dropped**, never mapped to ham or spam
* After cleaning: **5,157 rows** (ham 4,516 · spam 641)

The machine-readable audit produced by every training run is written to
[`../models/data_quality_report.json`](../models/data_quality_report.json).

## Loading

Always load through the preprocessing helpers so the audit/cleaning rules
apply consistently:

```python
from src.preprocessing import load_dataset, clean_dataset

df_raw = load_dataset()          # raw frame, portable relative path
df_clean, report = clean_dataset(df_raw)   # 5,157 validated rows
```
