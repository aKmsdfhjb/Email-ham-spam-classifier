# Upwork — Portfolio Project

## Project title
Email/SMS Spam Detection with Python, NLP and Scikit-learn

## Role
Python Machine Learning Developer

## Project overview
Developed an end-to-end text-classification portfolio project that predicts whether a short message is legitimate (HAM) or spam. The implementation includes dataset validation, TF-IDF feature extraction, a comparison of four classical machine-learning models, a reusable prediction pipeline, and a Streamlit demonstration interface.

## Work completed
- Audited a 5,573-row CSV and identified one malformed label record.
- Removed invalid records and 415 exact duplicate rows, leaving 5,157 clean examples.
- Built reproducible TF-IDF + classifier pipelines and used a stratified 80/20 split.
- Evaluated Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest.
- Selected Multinomial Naive Bayes by spam-class F1.
- Added a Streamlit interface, CLI, automated tests and CI workflow.

## Evaluation
On the held-out test set of 1,032 messages, the selected model achieved 98.16% accuracy, 98.23% spam precision, 86.72% spam recall and 92.12% spam F1. Results are specific to this dataset and split; they should not be interpreted as guaranteed performance on a client's data.

## Tools and skills
Python, Pandas, NumPy, Scikit-learn, TF-IDF, NLP, Joblib, Streamlit, pytest, GitHub Actions, Git.

## Suggested portfolio attachments
- docs/screenshots/portfolio-hero.png
- docs/screenshots/portfolio-models.png
- docs/screenshots/app-home.png
- docs/screenshots/app-spam.png
- docs/screenshots/app-mobile.png

## Suggested service positioning
Use this project as evidence of skills relevant to custom text classification, NLP prototypes, data cleaning, model evaluation and lightweight ML demos. For a client engagement, first clarify the client's dataset, labels, target metric, privacy requirements and deployment environment. Do not promise a particular accuracy before testing on their data.

## Public links
- GitHub: https://github.com/aKmsdfhjb/Email-ham-spam-classifier
- Portfolio: https://akmsdfhjb.github.io/Email-ham-spam-classifier/ (verify before sharing)
- Live demo: insert the verified Streamlit URL only after deployment.
