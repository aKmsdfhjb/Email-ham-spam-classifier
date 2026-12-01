# Installation Guide

## Requirements

* **Python 3.10 or newer** (`python --version`)
* pip, git
* ~200 MB disk (dependencies + model)

## Standard install (any OS)

```bash
git clone https://github.com/aKmsdfhjb/Email-ham-spam-classifier.git
cd Email-ham-spam-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Verify the install

```bash
python train.py                  # ~5 s → writes models/*.joblib & *.json
python predict.py "FREE entry! You have won a prize. Click here!"
python -m pytest tests/ -v       # 39 tests, ~30 s (boots Streamlit too)
streamlit run app.py             # → http://localhost:8501
```

Expected: training prints four model blocks and saves the winner; the CLI
prints a verdict with confidence; pytest ends with **39 passed**.

## Dependency list (requirements.txt)

| Package | Role |
|---|---|
| pandas, numpy | data handling |
| scikit-learn | TF-IDF, models, metrics, calibration |
| joblib | model serialisation |
| streamlit | web app |
| pytest | test runner |

Install ranges are bounded (`<next-major`) for reproducibility without
pinning patch versions.

## Troubleshooting install issues

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: pandas` | you skipped `pip install -r requirements.txt` or activated the wrong venv |
| `Dataset not found` | run from the repository root (config paths are relative) |
| Streamlit port busy | `streamlit run app.py --server.port 8502` |
| Old Python (`< 3.10`) | install 3.10+ — `python3.10 -m venv .venv` |

See [[Troubleshooting]] for the full list.
