# Fiverr — Portfolio Project Entry

## Project title
Email HAM/SPAM Classifier | Python, NLP & Machine Learning

## Short description
Built a Python text-classification project that distinguishes legitimate messages from spam using TF-IDF and four machine-learning algorithms, with a Streamlit interface for testing messages.

## Full description
This portfolio project demonstrates an end-to-end machine-learning workflow for classifying email/SMS-style text as HAM or SPAM.

I audited and cleaned the original message dataset, handled malformed labels and duplicate records, and built reproducible scikit-learn pipelines using TF-IDF. I compared Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest on the same stratified hold-out split. The selected model is served through a Streamlit application, with a command-line prediction option and automated tests.

**Verified evaluation on the held-out test split:**
- Accuracy: 98.16%
- Spam precision: 98.23%
- Spam recall: 86.72%
- Spam F1-score: 92.12%
- Test set: 1,032 messages

These are dataset-specific benchmark results, not a guarantee of performance on new business data. The model is intended as an educational demonstration and should not be used as the sole security or phishing defence.

## My contribution
- Dataset audit, cleaning and label validation
- TF-IDF feature extraction and model comparison
- Training, evaluation and Joblib model serialization
- Streamlit user interface and CLI prediction script
- Unit/integration tests and GitHub Actions workflow
- Documentation, architecture diagrams and responsive project landing page

## Skills / tags
Python · Machine Learning · Natural Language Processing · Text Classification · Scikit-learn · TF-IDF · Pandas · Streamlit · Model Evaluation · GitHub Actions

## Media to attach
1. Portfolio landing-page screenshot: docs/screenshots/portfolio-hero.png
2. Application home screenshot: docs/screenshots/app-home.png
3. Spam prediction screenshot: docs/screenshots/app-spam.png
4. Model comparison screenshot: docs/screenshots/portfolio-models.png
5. Mobile application screenshot: docs/screenshots/app-mobile.png

Attach a short real screen recording after deployment. Do not label static screenshots as a live application demo.

## Links
- Source code: https://github.com/aKmsdfhjb/Email-ham-spam-classifier
- Portfolio page: https://akmsdfhjb.github.io/Email-ham-spam-classifier/ (publish only after Pages is enabled and verified)
- Live application: add the verified Streamlit URL after deployment; do not invent one.
