import requests

house = {
    "MedInc": 8.3252, 
    "HouseAge": 41, 
    "AveRooms": 6.984, 
    "AveBedrms": 1.0238,
    "Population": 322, 
    "AveOccup": 2.5556, 
    "Latitude": 37.88, 
    "Longitude": -122.23
    }

response = requests.post("http://127.0.0.1:8000/predict", json=house)
print("Status:", response.status_code)
print("Response:", response.json())