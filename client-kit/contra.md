# Contra — Case Study

## Title
Email HAM/SPAM Classifier — NLP & Machine Learning

## One-line summary
An end-to-end Python NLP project that cleans a message dataset, compares four machine-learning classifiers and serves the selected model through a Streamlit demo.

## Challenge
Short text messages can be difficult to classify reliably because message wording varies and spam examples are a minority class. The raw dataset also contained duplicates and one malformed label record.

## Approach
1. Audited the raw CSV and investigated the unexpected label rather than assigning it to either class.
2. Removed the invalid row and duplicate examples, producing a clean dataset of 5,157 messages.
3. Built TF-IDF pipelines with a stratified train/test split to avoid fitting text features on held-out examples.
4. Compared Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest.
5. Selected the model with the strongest spam-class F1 and packaged it for reuse.
6. Built a Streamlit interface and CLI predictor, then added automated tests and CI.

## Results
The selected Multinomial Naive Bayes model achieved 98.16% accuracy and 92.12% spam F1 on a held-out set of 1,032 messages. Spam precision was 98.23%, while spam recall was 86.72%. The recall figure is important: some spam examples were still missed, so the project is not presented as a security guarantee.

## Deliverables
- Reproducible Python training pipeline
- Serialized scikit-learn model
- Streamlit demonstration application
- Command-line predictor
- Dataset-quality report and model metrics
- Automated test suite and GitHub Actions CI
- Swiss-editorial project landing page and technical documentation

## Stack
Python · Pandas · Scikit-learn · TF-IDF · Streamlit · Joblib · pytest · GitHub Actions · HTML · CSS · JavaScript

## Screenshots
Use the genuine project captures in docs/screenshots/: portfolio hero, model comparison, app home, spam result and mobile layout.

## Scope and limitations
This is a portfolio/learning project based on a public SMS-style dataset. It is not a production email gateway, phishing detector or guarantee against malicious messages. Metrics are dataset-specific and should not be transferred to a new dataset without evaluation.

## Links
- Repository: https://github.com/aKmsdfhjb/Email-ham-spam-classifier
- Project page: https://akmsdfhjb.github.io/Email-ham-spam-classifier/ (share after successful deployment)
- Live demo: add verified Streamlit Community Cloud URL when available.
