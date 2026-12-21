import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app=FastAPI(title="House Price Prediction API")

model=joblib.load("models/model.pkl")

class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict")
def predict(features: HouseFeatures):
    df=pd.DataFrame([features.model_dump()])
    prediction=model.predict(df)[0]
    print("Raw prediction:", prediction)
    return {"predictied_price": round(float(prediction)*100000,2)}
