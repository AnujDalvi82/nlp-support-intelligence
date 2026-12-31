"""Intent prediction: the finer 27-label task under category."""

from functools import lru_cache

from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.train import build_model


@lru_cache(maxsize=1)
def intent_model():
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    df = ds["train"].to_pandas()
    X_train, X_test, y_train, y_test = train_test_split(
        df["instruction"], df["intent"],
        test_size=0.2, random_state=42, stratify=df["intent"],
    )
    model = build_model()
    model.fit(X_train, y_train)
    return model


def predict_intent(text):
    model = intent_model()
    label = model.predict([text])[0]
    confidence = float(model.predict_proba([text])[0].max())
    return {"intent": label, "confidence": round(confidence, 4)}
