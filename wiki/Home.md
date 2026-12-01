# Email HAM/SPAM Classifier — Wiki

Welcome to the complete documentation for the **Email HAM/SPAM
Classifier**, a reproducible scikit-learn project that separates legitimate
messages from unsolicited ones.

**Quick links:** [Repository](https://github.com/aKmsdfhjb/Email-ham-spam-classifier) ·
[Portfolio site](https://akmsdfhjb.github.io/Email-ham-spam-classifier/) ·
[README](https://github.com/aKmsdfhjb/Email-ham-spam-classifier#readme)

## Start here

| I want to… | Go to |
|---|---|
| Understand the project in 2 minutes | [[Project-Overview]] |
| Run everything locally | [[Installation-Guide]] |
| Learn about the data | [[Dataset-Documentation]] |
| See how rows are cleaned | [[Data-Preprocessing]] |
| Understand the model | [[Model-Architecture]] |
| Re-run training | [[Training-Methodology]] |
| Check the numbers | [[Evaluation-and-Results]] |
| Use the web app | [[Application-Guide]] |
| Ship it | [[Deployment-Guide]] |
| Fix a problem | [[Troubleshooting]] |
| See what's next | [[Future-Improvements]] |
| Find sources | [[References]] |

## The 60-second summary

```bash
git clone https://github.com/aKmsdfhjb/Email-ham-spam-classifier.git
cd Email-ham-spam-classifier
pip install -r requirements.txt
python train.py          # trains 4 models, saves the best one
streamlit run app.py     # → http://localhost:8501
```

**Headline result (verified):** Multinomial Naive Bayes +
TF-IDF → **98.16 % accuracy**, **92.12 % spam F1** on a 1,032-message
held-out test set.

```mermaid
flowchart LR
    A[email.csv] --> B[Audit + clean]
    B --> C[Stratified split]
    C --> D[TF-IDF in-pipeline]
    D --> E[Compare 4 models]
    E --> F[Best spam F1]
    F --> G[joblib model]
    G --> H[Streamlit app]
    G --> I[CLI]
```
