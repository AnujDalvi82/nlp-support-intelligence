# NLP Support Intelligence

Support ticket category classification with a fair comparison of classic NLP methods on the same train/test split.

## Dataset

[Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset): 26,872 English support messages, 11 categories, 27 intents.

**Honest note:** this dataset is synthetic and template-generated, so scores are near-perfect and inflated. They do not represent real-world performance. The value of this project is comparing methods fairly: same data, same split, same metric.

## What was compared

All methods use the same stratified split: 21,497 train / 5,375 test, `random_state=42`.
Preprocessing: lowercase, URL and placeholder removal, stopword removal, lemmatization (stemming as comparison).

| Method | Macro F1 |
|---|---|
| TF-IDF (unigrams + bigrams) + Logistic Regression | **0.9938** |
| Word2Vec skip-gram, averaged document vectors + Logistic Regression | 0.9921 |
| Word2Vec CBOW, averaged document vectors + Logistic Regression | 0.9909 |
| Pretrained GloVe (wiki-gigaword-100), averaged + Logistic Regression | 0.9766 |

Bag of Words and bigram Naive Bayes baselines, cosine-similarity ticket search, Word2Vec neighbours and error analysis are in the notebook: `playground/nlp-ticket-classification.ipynb`.

## Findings

- TF-IDF with bigrams wins on this dataset. Exact discriminative words and word pairs carry the signal.
- Skip-gram slightly beats CBOW here.
- Pretrained GloVe underperforms despite a 400,000-word vocabulary. General Wikipedia vectors are not tuned to support-ticket language, and averaging loses exact keyword and bigram signals. Domain-trained embeddings beat general pretrained ones here.
- Error analysis: TF-IDF got 36 of 5,375 test tickets wrong. The mistakes are ambiguous or typo-heavy messages, for example an INVOICE ticket predicted as REFUND.

## Project structure

- `playground/nlp-ticket-classification.ipynb` - full experiment notebook with explanations
- `src/text_cleaning.py` - `clean()` and `tokens()` from the notebook
- `src/preprocessing.py` - tokenization, stopwords, vocabulary building
- `src/train.py` - train the TF-IDF + Logistic Regression model
- `src/predict.py` - predict one ticket with confidence
- `api/main.py` - small FastAPI service
- `app.py` - small Streamlit app to test predictions
- `tests/` - unit tests

## Run

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python -m src.train
python -m src.predict
uvicorn api.main:app --reload
streamlit run app.py
```

Then POST to `/predict`:

```json
{"text": "where is my refund money"}
```

Example predictions from the locally trained model:

```
where is my refund money -> {'category': 'REFUND', 'confidence': 1.0}
I cannot login to my account -> {'category': 'ACCOUNT', 'confidence': 0.9999}
please cancel my subscription -> {'category': 'SUBSCRIPTION', 'confidence': 0.9561}
```

Full local training output: `reports/training-report.md`.

## Tests

```bash
pytest
```

## Live demo

https://nlp-support-intelligence-l26hasgqw8h4fmngngdnqk.streamlit.app

## Deploy on Streamlit Community Cloud

Main file: `app.py`. Requirements are in `requirements.txt`.
No saved model is committed. On first use, the app downloads NLTK data,
loads the Bitext dataset and trains the selected method once, then caches it.
First prediction after a cold start is slow for that reason.

## Production pieces

- Intent prediction: 27 finer labels under the 11 categories (`src/intent.py`).
- Prediction logging: every prediction is appended to `logs/predictions.csv`;
  confidence below 0.70 is flagged `needs_review` for a human queue.
- Extractive summary: best sentences by content-word frequency, no invented words.
- Docker: `docker build -t nlp-support .` then
  `docker run -p 8000:8000 nlp-support` serves the FastAPI app.
- CI: tests should run on every push (`.github/workflows/tests.yml`).

Still missing for real production: real (non-synthetic) ticket data,
drift monitoring over time, and authentication on the API.

Intent classification (27 labels, same split): macro F1 0.9902,
53 wrong of 5,375. Weakest intents: delivery_options 0.950,
track_order 0.969, change_order 0.972. Measured locally with
`python -m src.evaluate_intent`.
