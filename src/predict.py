"""Predict the category of one support ticket."""

import joblib

MODEL_PATH = "models/ticket_classifier.joblib"

_model = None


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        _model = joblib.load(path)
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
