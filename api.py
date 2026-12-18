from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI
from joblib import load
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

model = load(MODEL_PATH)

app = FastAPI(title="Housing Value Prediction API")


class District(BaseModel):
    longitude: float = Field(ge=-180, le=180)
    latitude: float = Field(ge=-90, le=90)
    housing_median_age: float = Field(ge=0)
    total_rooms: float = Field(gt=0)
    total_bedrooms: Optional[float] = Field(default=None, ge=0)
    population: float = Field(gt=0)
    households: float = Field(gt=0)
    median_income: float = Field(ge=0)
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN"]


class Prediction(BaseModel):
    median_house_value: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(district: District) -> Prediction:
    features = pd.DataFrame([district.model_dump()])
    features["total_bedrooms"] = features["total_bedrooms"].astype(float)
    value = float(model.predict(features)[0])
    return Prediction(median_house_value=round(value, 2))
