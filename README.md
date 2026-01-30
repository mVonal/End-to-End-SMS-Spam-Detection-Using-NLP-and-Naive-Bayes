# End-to-End SMS Spam Detection Using NLP and Naive Bayes

This project implements an end-to-end SMS spam detection system using Natural Language Processing (NLP) techniques and the Multinomial Naive Bayes algorithm. It demonstrates the full machine learning workflow, from raw text preprocessing to model training, evaluation, and persistence.

## 🚀 Project Overview

Spam messages pose both usability and security risks, often serving as vectors for phishing, fraud, or malware distribution.  
This project aims to automatically classify SMS messages as **Spam** or **Not-Spam (Ham)** using probabilistic modeling.

Key highlights:
- Text preprocessing using NLTK
- Feature extraction with Bag-of-Words (unigrams + bigrams)
- Classification using Multinomial Naive Bayes
- Hyperparameter tuning with GridSearchCV
- Model evaluation on unseen messages
- Model persistence using joblib

---

## 🧠 Model Choice: Why Naive Bayes?

Naive Bayes is particularly effective for text classification because:
- It handles high-dimensional feature spaces efficiently
- It works well with sparse data
- It provides probabilistic outputs for interpretability
- It performs strongly despite its simplifying independence assumptions

---

## 🧹 Text Preprocessing Pipeline

Each SMS message undergoes the following preprocessing steps:

1. **Lowercasing**  
   Ensures consistent token representation

2. **Selective Character Removal**  
   Removes noise while preserving `$` and `!`, which are informative in spam

3. **Tokenization**  
   Splits messages into individual words

4. **Stop Word Removal**  
   Eliminates non-informative common words

5. **Stemming**  
   Reduces words to their base forms

6. **Rejoining Tokens**  
   Produces clean text suitable for vectorization

All preprocessing steps are consistently applied during both training and inference.

---

## 🔢 Feature Extraction

- **Method**: Bag-of-Words
- **Tool**: `CountVectorizer`
- **N-grams**: Unigrams and Bigrams `(1, 2)`
- **Filtering**:
  - `min_df = 1`
  - `max_df = 0.9`

This representation captures both individual word frequency and limited contextual information.

---

## 🏗️ Training Pipeline

A Scikit-learn `Pipeline` is used to combine:

- `CountVectorizer`
- `MultinomialNB`

Hyperparameter tuning is performed using `GridSearchCV` with:
- 5-fold cross-validation
- F1-score as the evaluation metric
- Alpha smoothing values ranging from `0.01` to `1.0`

---

## 📊 Evaluation

The trained model is evaluated on previously unseen SMS messages, including:
- Promotional offers
- Urgent security alerts
- Casual conversations
- Appointment reminders

Predictions include:
- Spam / Not-Spam label
- Class probabilities for transparency

---

## 💾 Model Persistence

The trained pipeline is saved using `joblib`, allowing it to be reused without retraining:

```python
joblib.dump(best_model, "spam_detection_model.joblib")
