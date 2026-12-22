import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID_HOUSE = {"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.0238,
               "Population": 322, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}

def test_health():
    response=client.get("/health")
    assert response.status_code==200
    assert response.json()=={"status":"ok"}

def test_predict_valid():
    response=client.post("/predict",json=VALID_HOUSE)
    assert response.status_code==200
    price=response.json()["predicted_price"]
    assert 0 < price <= 500_000

def test_practice_text_input():
    house={**VALID_HOUSE, "MedInc":"hello"}
    response=client.post("/predict",json=house)
    assert response.status_code==422

@pytest.mark.parametrize("field,value",[("AveRooms",-3),("Latitude",60),("Population",0)])
def test_practice_out_of_range(field,value):
    house={**VALID_HOUSE, field: value}
    response=client.post("/predict",json=house)
    assert response.status_code==422

