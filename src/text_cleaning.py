"""Text cleaning used in the ticket classification notebook.

clean() normalises one raw ticket message.
tokens() splits it into words, removes English stopwords,
and lemmatizes by default (stemming is the comparison option).
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

for _resource, _package in [("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet")]:
    try:
        nltk.data.find(_resource)
    except LookupError:
        nltk.download(_package, quiet=True)

STOP = set(stopwords.words("english"))

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\{\{.*?\}\}", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokens(text, mode="lemma"):
    words = [w for w in clean(text).split() if w not in STOP]
    if mode == "stem":
        return [stemmer.stem(w) for w in words]
    if mode == "lemma":
        return [lemmatizer.lemmatize(w) for w in words]
    return words
