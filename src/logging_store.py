"""Prediction logging for monitoring.

Every prediction is appended to logs/predictions.csv with its
confidence. Low-confidence rows are the review queue: in a real
deployment a human checks those and they become new training data.
"""

import csv
import os
from datetime import datetime, timezone

LOG_PATH = "logs/predictions.csv"
LOW_CONFIDENCE = 0.70


def log_prediction(text, method, category, confidence, intent=""):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp_utc", "text", "method", "category", "intent", "confidence", "needs_review"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            text, method, category, intent, confidence,
            confidence < LOW_CONFIDENCE,
        ])
    return confidence < LOW_CONFIDENCE
