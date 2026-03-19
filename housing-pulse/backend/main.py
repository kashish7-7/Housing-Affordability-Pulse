from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Use the original pkl file — it works fine
model = joblib.load("model.pkl")

CITY_MAP = {
    "bangalore": 0,
    "chennai": 1,
    "delhi": 2,
    "hyderabad": 3,
    "kolkata": 4,
    "mumbai": 5
}

class PredictRequest(BaseModel):
    city: str
    area: str
    bhk: int
    size: int
    people: int
    rent_budget: int

@app.post("/predict")
def predict(req: PredictRequest):
    city_enc = CITY_MAP.get(req.city.lower(), 0)
    features = [[city_enc, 0, req.bhk, req.size, 1, 1]]
    predicted_rent = float(model.predict(features)[0])

    people = req.people
    food      = round(4500 * (1 + (people - 1) * 0.6))
    transport = round(2200 * (1 + (people - 1) * 0.2))
    misc      = round(2000 * people * 0.7)
    total     = req.rent_budget + food + transport + misc

    return {
        "predicted_market_rent": round(predicted_rent),
        "rent":                  req.rent_budget,
        "food":                  food,
        "transport":             transport,
        "misc":                  misc,
        "total_monthly_cost":    total,
        "city":                  req.city,
        "people":                people
    }

@app.get("/")
def root():
    return {"message": "Housing Pulse API is running!"}
