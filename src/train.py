"""Train the ticket category classifier.

Best model from the notebook comparison:
TF-IDF (unigrams + bigrams) with Logistic Regression,
macro F1 0.9938 on the held-out test split.
Dataset is synthetic, so that score is inflated;
see the notebook for the full method comparison.
"""

import os

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.text_cleaning import tokens


def load_data():
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    df = ds["train"].to_pandas()
    return df["instruction"], df["category"]


def build_model():
    vectorizer = TfidfVectorizer(
        tokenizer=tokens,
        token_pattern=None,
        min_df=2,
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    classifier = LogisticRegression(max_iter=1000, C=10)
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = build_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(classification_report(y_test, pred))
    print("macro F1", round(f1_score(y_test, pred, average="macro"), 4))
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/ticket_classifier.joblib")
    print("saved models/ticket_classifier.joblib")


if __name__ == "__main__":
    main()
