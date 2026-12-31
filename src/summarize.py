"""Extractive ticket summary.

Scores each sentence by how many frequent content words it holds,
then keeps the best sentences in original order. No model needed,
so it works offline and never invents words the customer did not use.
"""

import re
from collections import Counter

from src.text_cleaning import tokens


def summarize(text, max_sentences=2):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) <= max_sentences:
        return text.strip()
    freq = Counter(tokens(text))
    scored = []
    for i, sentence in enumerate(sentences):
        words = tokens(sentence)
        score = sum(freq[w] for w in words) / max(len(words), 1)
        scored.append((score, i, sentence))
    best = sorted(scored, reverse=True)[:max_sentences]
    return " ".join(sentence for _, _, sentence in sorted(best, key=lambda x: x[1]))
