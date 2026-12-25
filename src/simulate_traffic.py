import requests
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from src.train import load_config

config=load_config()

data=fetch_california_housing(as_frame=True)
_, X_test = train_test_split(data.data, test_size=config["data"]["test_size"],
                             random_state=config["data"]["random_state"])
sample=X_test.sample(n=200,random_state=1)

DRIFT=False
if DRIFT:
    sample["MedInc"]=sample["MedInc"]*1.05
    sample["HouseAge"]=sample["HouseAge"]+1


accepted, rejected=0,0
for _, row in sample.iterrows():
    response=requests.post("http://127.0.0.1:8000/predict", json=row.to_dict())
    if response.status_code==200:
        accepted+=1
    else:
        rejected+=1
print(f"Accepted: {accepted}, Rejected: {rejected}")