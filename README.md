# 📩 SMS Spam Detector

An end-to-end NLP project that classifies SMS messages as spam or ham.

**Live demo:** https://spam-app-nytenakkbbumdxq3usg8qb.streamlit.app/

> ⚠️ Learning project, not a production spam filter.

## What I built

- Used the SMS Spam Collection dataset (5,572 messages, ~13% spam)
- Removed ~400 duplicate messages to avoid train/test leakage
- Built scikit-learn Pipelines (TF-IDF with unigrams + bigrams, then a classifier)
- Compared Naive Bayes, Logistic Regression and Linear SVM with 5-fold stratified cross-validation
- Chose Naive Bayes for the highest precision and F1
- Tuned the decision threshold (0.451) on cross-validated training predictions, not the test set
- Built a Streamlit app and deployed it on Streamlit Community Cloud

## Model comparison (5-fold CV on training data)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Naive Bayes | 0.981 | 0.885 | 0.930 |
| Logistic Regression | 0.913 | 0.916 | 0.914 |
| Linear SVM | 0.948 | 0.904 | 0.925 |

## Final results (test set, 1,034 messages)

| Metric (spam class) | Value |
|---|---|
| Precision | 0.98 |
| Recall | 0.90 |
| F1 | 0.94 |
| Threshold | 0.451 |

Only 3 legitimate messages were wrongly flagged as spam out of 903.

## Tech stack

Python, pandas, scikit-learn, Streamlit, joblib

## Run locally

    git clone https://github.com/troooper-s/spam-app.git
    cd spam-app
    pip install -r requirements.txt
    streamlit run app.py

## Limitations

- Trained on English SMS data, so Hinglish and other languages may be misclassified
- Unseen words (like OTP codes) are ignored by the vocabulary
- Threshold tuning had only a marginal effect, because Naive Bayes probabilities are very extreme
- Test set has only 131 spam messages, so metrics can shift by a point or two