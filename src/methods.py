"""Compare classification methods on one ticket.

TF-IDF uses the saved model. Word2Vec skip-gram, Word2Vec CBOW
and pretrained GloVe build averaged document vectors and train
Logistic Regression on the same split as the notebook.
First use of each embedding method trains or downloads it,
so it takes longer. Results are cached in the process.
"""

from functools import lru_cache

import numpy as np
from datasets import load_dataset
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.predict import predict_ticket
from src.text_cleaning import tokens

METHODS = [
    "TF-IDF + Logistic Regression",
    "Word2Vec skip-gram",
    "Word2Vec CBOW",
    "Pretrained GloVe",
]


def doc_vec(text, wv, vector_size):
    vecs = [wv[w] for w in tokens(text) if w in wv]
    if vecs:
        return np.mean(vecs, axis=0)
    return np.zeros(vector_size)


@lru_cache(maxsize=1)
def load_split():
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    df = ds["train"].to_pandas()
    X_train, X_test, y_train, y_test = train_test_split(
        df["instruction"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"],
    )
    return X_train, y_train


@lru_cache(maxsize=3)
def embedding_classifier(method):
    X_train, y_train = load_split()
    if method == "Pretrained GloVe":
        import gensim.downloader as api
        wv = api.load("glove-wiki-gigaword-100")
        vector_size = 100
    else:
        sentences = [tokens(text) for text in X_train]
        sg = 1 if method == "Word2Vec skip-gram" else 0
        model = Word2Vec(
            sentences, vector_size=100, window=5, min_count=2,
            sg=sg, negative=5, epochs=20, workers=4, seed=42,
        )
        wv = model.wv
        vector_size = model.vector_size
    Xtr = np.vstack([doc_vec(text, wv, vector_size) for text in X_train])
    clf = LogisticRegression(max_iter=1000, C=10)
    clf.fit(Xtr, y_train)
    return wv, vector_size, clf


def predict_with_method(text, method):
    if method == METHODS[0]:
        return predict_ticket(text)
    wv, vector_size, clf = embedding_classifier(method)
    vec = doc_vec(text, wv, vector_size).reshape(1, -1)
    label = clf.predict(vec)[0]
    confidence = float(clf.predict_proba(vec)[0].max())
    return {"category": label, "confidence": round(confidence, 4)}
