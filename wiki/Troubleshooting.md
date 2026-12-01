# Troubleshooting

## Training

| Error / symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: Dataset not found at '…email.csv'` | wrong working directory | run `python train.py` from the repo root |
| `ValueError: Dataset is missing required column(s)` | wrong/edited CSV | restore `email.csv` (columns must be `Category`, `Message`) |
| `Unknown label(s) […]` from `encode_labels` | a new corrupt label appeared in the data | inspect it — `investigate_labels()` reports every raw value; extend the cleaning policy deliberately, never silently |
| Different metrics after re-run | changed data, seed or dependencies | metrics are only stable with the same `email.csv` + `config.RANDOM_STATE` + dependency range |

## Prediction / CLI

| Error | Cause | Fix |
|---|---|---|
| `Trained model not found at '…'` | `models/spam_classifier.joblib` missing | `python train.py` |
| `Message is empty — please type something.` | blank input | type a message first |
| `Message is too long (max 10,000…)` | input over the cap | shorten the message |
| `Message must be a string.` | non-string input (API misuse) | pass `str` |

## Streamlit app

| Symptom | Fix |
|---|---|
| Red panel: *Trained model not found* | run `python train.py`, then reload the browser |
| Blank page / can't connect | check the terminal running `streamlit run app.py`; confirm port with `--server.port 8502` |
| `Port 8501 is already in use` | another process owns the port → change `--server.port` |
| XSRF/origin errors behind a proxy | set `[server] enableXsrfProtection = false` **only** on trusted internal networks, or proxy the origin correctly (see [[Deployment-Guide]]) |
| Styles look unthemed | confirm `.streamlit/config.toml` exists in the working directory |

## Tests

| Symptom | Fix |
|---|---|
| `Trained model missing — run python train.py` | CI does this automatically; locally train first |
| Streamlit startup test fails on a slow machine | it waits up to 60 s; check antivirus/firewall isn't blocking loopback |
| `address already in use` | the test picks a free random port; make sure nothing monkey-patches `socket` |

## Environment

```bash
python --version                 # must be 3.10+
pip install -r requirements.txt  # reinstall if weird ImportErrors persist
python -m pytest tests/ -q       # fast health check
```

## Getting more detail

* Training prints the full audit + label investigation on every run.
* `models/data_quality_report.json` keeps the last audit.
* `models/metrics.json` keeps every candidate's metrics from the last run.
* For anything else, open a GitHub issue with the exact traceback.
