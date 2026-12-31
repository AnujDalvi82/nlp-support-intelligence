"""Predict the category of one support ticket."""

import os

import joblib

MODEL_PATH = "models/ticket_classifier.joblib"

_model = None


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        if os.path.exists(path):
            _model = joblib.load(path)
        else:
            # Cloud deploy: no saved model in the repo, train it once.
            from src.train import build_model, load_data
            from sklearn.model_selection import train_test_split

            X, y = load_data()
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            _model = build_model()
            _model.fit(X_train, y_train)
    return _model


def predict_ticket(text):
    model = load_model()
    label = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    confidence = float(probabilities.max())
    return {"category": label, "confidence": round(confidence, 4)}


if __name__ == "__main__":
    examples = [
        "where is my refund money",
        "I cannot login to my account",
        "please cancel my subscription",
    ]
    for example in examples:
        print(example, "->", predict_ticket(example))
