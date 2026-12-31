"""Small Streamlit app to test the ticket classifier.

Run from the project root:
    streamlit run app.py
"""

import streamlit as st

from src.predict import predict_ticket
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

if st.button("Predict category", type="primary"):
    if not text.strip():
        st.warning("Write a ticket first.")
    else:
        result = predict_ticket(text)
        st.success(f"Category: {result['category']}")
        st.metric("Confidence", f"{result['confidence']:.2%}")
        with st.expander("How the text was cleaned"):
            st.write("Cleaned:", clean(text))
            st.write("Tokens:", tokens(text))
            st.write("Stemmed:", tokens(text, mode="stem"))
