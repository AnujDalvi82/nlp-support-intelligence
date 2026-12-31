"""Small Streamlit app to test the ticket classifier.

Run from the project root:
    streamlit run app.py
"""

import streamlit as st

from src.intent import predict_intent
from src.logging_store import log_prediction
from src.methods import METHODS, predict_with_method
from src.summarize import summarize
from src.text_cleaning import clean, tokens

st.set_page_config(page_title="NLP Support Intelligence", page_icon="🎫")

st.title("NLP Support Intelligence")
st.write("Type a support ticket. The model predicts its category.")
st.caption("TF-IDF (unigrams + bigrams) + Logistic Regression. Trained on the synthetic Bitext dataset, so confidence is optimistic.")

examples = [
    "where is my refund money",
    "I cannot login to my account",
    "please cancel my subscription",
    "my package has not arrived yet",
    "how do I download my invoice",
]

example = st.selectbox("Try an example, or write your own below", [""] + examples)
text = st.text_area("Ticket text", value=example, height=100)
method = st.selectbox("Classification method", METHODS)
st.caption("First use of Word2Vec or GloVe trains or downloads that method, so it takes longer. After that it is cached.")

if st.button("Predict category", type="primary"):
    if not text.strip():
        st.warning("Write a ticket first.")
    else:
        with st.spinner(f"Running {method}..."):
            result = predict_with_method(text, method)
        intent = predict_intent(text)
        needs_review = log_prediction(text, method, result["category"], result["confidence"], intent["intent"])
        st.success(f"Category: {result['category']}")
        st.metric("Confidence", f"{result['confidence']:.2%}")
        st.write(f"Intent: {intent['intent']} ({intent['confidence']:.2%})")
        st.write("Summary:", summarize(text))
        if needs_review:
            st.warning("Low confidence. In production this ticket goes to a human review queue.")
        with st.expander("How the text was cleaned"):
            st.write("Cleaned:", clean(text))
            st.write("Tokens:", tokens(text))
            st.write("Stemmed:", tokens(text, mode="stem"))
