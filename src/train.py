from pathlib import Path
import yaml
import joblib
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    
    config = load_config()

    mlflow.set_experiment("house-price-prediction")

    data=fetch_california_housing(as_frame=True)
    X,y=data.data, data.target

    X_train, X_test, y_train, y_test=train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )

    with mlflow.start_run():

        mlflow.log_params(config["model"])
        mlflow.log_param("test_size", config["data"]["test_size"])

        model=RandomForestRegressor(
                n_estimators=config["model"]["n_estimators"],
                max_depth=config["model"]["max_depth"],
                random_state=config["model"]["random_state"]
            )
        
        model.fit(X_train, y_train)
        train_preds = model.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_preds))
        print(f"Train RMSE: {train_rmse:.4f}")
        
        preds=model.predict(X_test)
        rmse=np.sqrt(mean_squared_error(y_test,preds))
        r2=r2_score(y_test, preds)
        print(f"RMSE: {rmse: .4f}")
        print(f"R2: {r2: .4f}")

        mlflow.log_metric("rmse",rmse)
        mlflow.log_metric("r2",r2)
        mlflow.log_metric("train_rmse",train_rmse)

        mlflow.sklearn.log_model(model,
                                name="model",            
                                skops_trusted_types=["sklearn.tree._tree.Tree"],
                                )

        Path(config["paths"]["model_output"]).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, config["paths"]["model_output"])
        print(f"Model saved to {config['paths']['model_output']}")
        
if __name__ == "__main__":
    main()

