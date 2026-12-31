"""Measure intent classification on the same split as category.

Run from the project root:
    python -m src.evaluate_intent
"""

from datasets import load_dataset
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from src.train import build_model


def main():
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    df = ds["train"].to_pandas()
    X_train, X_test, y_train, y_test = train_test_split(
        df["instruction"], df["intent"],
        test_size=0.2, random_state=42, stratify=df["intent"],
    )
    model = build_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(classification_report(y_test, pred, digits=3))
    print("intent macro F1", round(f1_score(y_test, pred, average="macro"), 4))
    print("wrong", int((pred != y_test.values).sum()), "of", len(y_test))


if __name__ == "__main__":
    main()
