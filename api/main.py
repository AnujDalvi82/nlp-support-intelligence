"""Small FastAPI service for ticket category prediction.

Run from the project root:
    uvicorn api.main:app --reload
Then POST {"text": "where is my refund money"} to /predict
"""

from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_ticket

app = FastAPI(title="NLP Support Intelligence")


class Ticket(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(ticket: Ticket):
    return predict_ticket(ticket.text)
