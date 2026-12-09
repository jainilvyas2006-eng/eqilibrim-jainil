"""Optional bonus: FastAPI endpoint.  Run: uvicorn app:app --reload
POST /predict  {"text": "your sms"}"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predict import predict_sms

app = FastAPI(title="SMS Spam Detector")


class SMS(BaseModel):
    text: str


@app.post("/predict")
def predict(sms: SMS):
    try:
        return predict_sms(sms.text)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
