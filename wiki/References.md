# References

## Primary sources in this repository

* [README](https://github.com/aKmsdfhjb/Email-ham-spam-classifier#readme) — full project documentation
* [`train.py`](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/blob/main/train.py) — training entry point
* [`src/preprocessing.py`](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/blob/main/src/preprocessing.py) — cleaning rules
* [`models/metrics.json`](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/blob/main/models/metrics.json) — verified metrics
* [`models/data_quality_report.json`](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/blob/main/models/data_quality_report.json) — dataset audit
* [`docs/architecture.md`](https://github.com/aKmsdfhjb/Email-ham-spam-classifier/blob/main/docs/architecture.md) — architecture deep-dive

## Dataset

* The repository's original `SMS Spam Collection` style dataset
  (5,573 labelled messages), preserved from the project's initial upload.
  Commonly used for teaching text classification; see the original
  repository history for provenance.

## Libraries & documentation

1. **scikit-learn** — Pipelines, TF-IDF, metrics:
   <https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html>
2. **scikit-learn** — `TfidfVectorizer`:
   <https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html>
3. **scikit-learn** — `CalibratedClassifierCV`:
   <https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html>
4. **pandas** — data frames:
   <https://pandas.pydata.org/docs/>
5. **Streamlit** — API & deployment:
   <https://docs.streamlit.io/>
6. **Joblib** — model persistence:
   <https://joblib.readthedocs.io/>
7. **pytest** — testing:
   <https://docs.pytest.org/>

## Methodology references

8. C. D. Manning, P. Raghavan, H. Schütze, *Introduction to Information
   Retrieval* — TF-IDF & Naive Bayes for text classification.
9. T. Joachims, *Text Categorization with Support Vector Machines* (2002) —
   linear SVMs for text.
10. Google Machine Learning Crash Course — precision/recall trade-offs:
    <https://developers.google.com/machine-learning/crash-course/classification/precision-and-recall>

## Tooling

11. GitHub Actions — deployment jobs:
    <https://docs.github.com/en/actions>
12. Playfair Display font (SIL OFL 1.1) by Claus Eggers Sørensen:
    <https://github.com/google/fonts/tree/main/ofl/playfairdisplay>

---

*Wiki maintained alongside the repository; if a page drifts from the code,
trust the code and open a PR against `wiki/`.*
