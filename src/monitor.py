import sys
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from src.train import load_config

config=load_config()
data=fetch_california_housing(as_frame=True)
reference,_=train_test_split(data.data, test_size=config["data"]["test_size"], random_state=config["data"]["random_state"])

log_path=sys.args[1] if len(sys.argv) > 1 else "logs/predictions.csv"
current=pd.read_csv(log_path).drop(columns=["timestamps","predicted_price"])
print(f"Refrences: {len(reference)} rows, Current: {len(current)} rows")

schema=DataDefinition(numerical_columns=list(reference.columns))
reference_ds=Dataset.from_pandas(reference, data_definition=schema)
current_ds=Dataset.from_pandas(current, data_definition=schema)

report=Report([DataDriftPreset()])
result=report.run(current_ds, reference_ds)
Path("reports").mkdir(exist_ok=True)
result.save_html("reports/drift_report.html")
print("Saved reports/drift_report.html")