import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from src.train import load_config

def test_model_rmse_below_threshold():
    config=load_config()
    data=fetch_california_housing(as_frame=True)
    _, X_test, _, y_test = train_test_split(
        data.data, 
        data.target,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )

    model=joblib.load(config["paths"]["model_output"])
    rmse=np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    assert rmse < 0.52, f"Model RMSE {rmse:.4f} is above the 0.52 threshold"

