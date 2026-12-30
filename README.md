# House Price Prediction – MLOps Pipeline

![CI](https://github.com/YOUR-USERNAME/house-price-prediction-mlops/actions/workflows/ci.yml/badge.svg)

I built this project to learn MLOps by taking a simple model all the way from a training script to a tested, containerized and monitored API.

The model is a random forest trained on the California Housing dataset. Most of the work went into the pipeline around it:

- config-driven, reproducible training
- experiment tracking with MLflow
- a FastAPI service with input validation
- Docker
- pytest tests for the API and for model quality
- GitHub Actions CI that retrains and tests on every push
- prediction logging and data drift detection with Evidently

## Results

Test RMSE is 0.506 (about $50k typical error) and R² is 0.805, using 100 trees with `max_depth=20`.

To test the monitoring, I simulated traffic where incomes went up 30% and every house was 10 years older. Evidently flagged both features (drift scores of 0.44 for `MedInc` and 0.80 for `HouseAge`). Normal traffic didn't trigger dataset drift.

![Drift report](docs/images/drift_report.png)

## Project structure

```
config.yaml              training settings
src/train.py             train, evaluate, log to MLflow, save model
src/eda.py               data exploration
src/simulate_traffic.py  sends requests to the API (normal or drifted)
src/monitor.py           drift report
app/main.py              FastAPI service
tests/                   API and model tests
Dockerfile
.github/workflows/ci.yml
```

## Running it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python src/train.py              # train the model
mlflow ui --port 5001            # view experiments
uvicorn app.main:app             # start the API (docs at /docs)
pytest -v                        # run tests
```

With Docker:

```bash
docker build -t house-price-api .
docker run -p 8000:8000 -v "$(pwd)/logs:/app/logs" house-price-api
```

Drift check (with the API running):

```bash
python -m src.simulate_traffic   # set DRIFT = True in the file to simulate drift
python -m src.monitor            # writes reports/drift_report.html
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.0238,
       "Population": 322, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}'
```

## Some decisions

- **Depth 20, 100 trees.** Depths 20, 25 and 30 gave the same test RMSE, so I kept the simplest. Doubling the trees improved RMSE by only 0.001.
- **Input validation.** The API rejects impossible values and coordinates outside California, since that's the only region the model knows. Only 16 of 20,640 real rows fall outside these limits.
- **Model quality test.** CI fails if test RMSE goes above 0.52, so a worse model can't be merged even when the code itself works.
- **Capped prices.** 992 prices in the dataset are capped at $500k. Dropping them from training (and keeping the same test set, so the comparison is fair) helped typical houses slightly but made the overall RMSE worse (0.528) and failed CI, so I kept them.

## Limitations

- The data is from 1990 and capped, so this is a learning project, not a real pricing tool
- Hyperparameters were picked on the test set, so a validation split would give a more honest score
- Drift checks are run by hand
- pandas is pinned below 3 because Evidently 0.7 doesn't support it yet

Next I'd like to add a model registry, cloud deployment, data versioning and scheduled retraining. I'm planning those for a follow-up project with data that changes over time.