import csv
import logging
import joblib
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi import HTTPException

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger=logging.getLogger(__name__)

LOG_FILE = Path("logs/predictions.csv")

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

FIELDS=["timestamps", *HouseFeatures.model_fields, "predicted_price"]

def log_prediction(features: dict, price: float):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    is_new_file=not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=FIELDS)
        if is_new_file:
            writer.writeheader()
        timestamp=datetime.now(timezone.utc).isoformat()
        writer.writerow({"timestamps":timestamp, **features, "predicted_price":price})

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict")
def predict(features: HouseFeatures):
    data=features.model_dump()
    df=pd.DataFrame([data])
    try: 
        prediction=model.predict(df)[0]
    except Exception: 
        logger.exception("prediction failed!")
        raise HTTPException(status_code=500, detail="Prediction Failed")
   
    price=round(float(prediction)*100000,2)
    try:
        log_prediction(data, price)
    except Exception:
        logger.warning("could not write prediction log",exc_info=True)
    logger.info("Prediction made: %s",price)
    return {"predicted_price": price}
