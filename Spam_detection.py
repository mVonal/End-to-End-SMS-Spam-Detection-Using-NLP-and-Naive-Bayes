#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SMS Spam Detection using Multinomial Naive Bayes

End-to-end pipeline:
- Data loading
- Text preprocessing
- Feature extraction (Bag-of-Words + Bigrams)
- Model training with GridSearchCV
- Evaluation on unseen messages
- Model persistence with joblib
"""

import re
import joblib
import pandas as pd
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV


# -------------------------
# NLTK SETUP
# -------------------------
def download_nltk_resources():
    """Download required NLTK datasets."""
    nltk.download("punkt")
    nltk.download("stopwords")


# -------------------------
# TEXT PREPROCESSING
# -------------------------
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def preprocess_message(message: str) -> str:
    """
    Preprocess a single SMS message.
    Steps:
    - Lowercase
    - Remove unwanted characters (keep $ and !)
    - Tokenize
    - Remove stop words
    - Apply stemming
    """
    message = message.lower()
    message = re.sub(r"[^a-z\s$!]", "", message)

    tokens = word_tokenize(message)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)


# -------------------------
# DATA LOADING
# -------------------------
def load_dataset(path: str) -> pd.DataFrame:
    """Load and clean the SMS Spam Collection dataset."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
    )

    df = df.drop_duplicates()
    df["message"] = df["message"].apply(preprocess_message)

    return df


# -------------------------
# MODEL TRAINING
# -------------------------
def train_model(messages, labels):
    """
    Train a Multinomial Naive Bayes model using GridSearchCV.
    Returns the best trained pipeline.
    """
    vectorizer = CountVectorizer(
        min_df=1,
        max_df=0.9,
        ngram_range=(1, 2),
    )

    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", MultinomialNB()),
    ])

    param_grid = {
        "classifier__alpha": [0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )

    grid_search.fit(messages, labels)

    print("Best model parameters:", grid_search.best_params_)
    return grid_search.best_estimator_


# -------------------------
# MODEL EVALUATION
# -------------------------
def evaluate_model(model):
    """Evaluate the trained model on example SMS messages."""
    new_messages = [
        "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/1234 to claim now.",
        "Hey, are we still meeting up for lunch today?",
        "Urgent! Your account has been compromised. Verify your details here: www.fakebank.com/verify",
        "Reminder: Your appointment is scheduled for tomorrow at 10am.",
        "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
    ]

    processed_messages = [preprocess_message(msg) for msg in new_messages]

    predictions = model.predict(processed_messages)
    probabilities = model.predict_proba(processed_messages)

    for i, msg in enumerate(new_messages):
        label = "Spam" if predictions[i] == 1 else "Not-Spam"
        spam_prob = probabilities[i][1]
        ham_prob = probabilities[i][0]

        print("Message:", msg)
        print("Prediction:", label)
        print(f"Spam Probability: {spam_prob:.2f}")
        print(f"Not-Spam Probability: {ham_prob:.2f}")
        print("-" * 60)


# -------------------------
# MAIN EXECUTION
# -------------------------
def main():
    download_nltk_resources()

    dataset_path = "sms_spam_collection/SMSSpamCollection"
    model_path = "models/spam_detection_model.joblib"

    df = load_dataset(dataset_path)

    X = df["message"]
    y = df["label"].apply(lambda x: 1 if x == "spam" else 0)

    model = train_model(X, y)

    evaluate_model(model)

    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
