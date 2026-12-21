import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi import HTTPException


app=FastAPI(title="House Price Prediction API")

model=joblib.load("models/model.pkl")

class HouseFeatures(BaseModel):
    MedInc: float=Field(gt=0,le=20)
    HouseAge: float=Field(ge=0,le=100)
    AveRooms: float = Field(gt=0, le=50)
    AveBedrms: float = Field(gt=0, le=20)
    Population: float = Field(ge=1)
    AveOccup: float= Field(gt=0, le=50)
    Latitude: float= Field(ge=32, le=42)
    Longitude: float= Field(ge=-125, le=-114)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict")
def predict(features: HouseFeatures):
    df=pd.DataFrame([features.model_dump()])
    try: 
        prediction=model.predict(df)[0]
    except Exception: 
        raise HTTPException(status_code=500, detail="Prediction Failed")
    print("Raw prediction:", prediction)
    return {"predictied_price": round(float(prediction)*100000,2)}
