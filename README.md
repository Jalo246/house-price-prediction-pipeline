# House Price Prediction Pipeline

## Project Overview

This project implements an end-to-end Machine Learning pipeline for predicting house prices using the Real Estate Valuation dataset.

It combines Machine Learning, experiment tracking, workflow orchestration, and API deployment.

## Technologies Used

- Python 3.12
- Pandas
- Scikit-learn
- MLflow
- Apache Airflow
- FastAPI
- Docker
- Uvicorn

## Project Architecture

1. **Data Preparation:** Loads and preprocesses the real estate dataset and splits it into training and testing datasets.
2. **Model Training:** Trains three Random Forest Regressor configurations.
3. **Experiment Tracking:** Uses MLflow to record model parameters, evaluation metrics, and trained models.
4. **Model Selection:** Selects the best model based on the lowest Mean Absolute Error (MAE).
5. **Workflow Orchestration:** Uses Apache Airflow to automate model training and model selection.
6. **API Deployment:** Uses FastAPI to expose a prediction endpoint.

## Project Structure

```text
house_price_pipeline/
├── api/
│   └── main.py
├── dags/
│   └── house_price_pipeline_dag.py
├── data/
│   ├── real_estate.xlsx
│   └── processed/
│       ├── train.csv
│       └── test.csv
├── models/
├── src/
│   ├── inspect_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   └── select_best_model.py
├── .gitignore
├── docker-compose.yaml
├── Dockerfile.airflow
└── README.md
```

## Model Configurations

Three Random Forest configurations were evaluated.

| Model | Number of Estimators | Maximum Depth |
|---|---:|---:|
| Model 1 | 50 | 5 |
| Model 2 | 100 | 10 |
| Model 3 | 200 | 15 |

## Best Model

The second configuration achieved the best results.

- Algorithm: Random Forest Regressor
- Number of estimators: 100
- Maximum depth: 10
- MAE: 3.914
- RMSE: 5.614
- R²: 0.812

## Airflow Workflow

The Airflow DAG is named `house_price_prediction_pipeline`.

It contains two tasks:

1. `train_model`
2. `select_best_model`

The training task runs before the model selection task.

## Running the API

Start the FastAPI application using Uvicorn:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open the interactive API documentation:

http://localhost:8000/docs

### Prediction Endpoint

**POST** `/predict`

Example request:

```json
{
  "transaction_date": 2013.5,
  "house_age": 20,
  "distance_to_mrt": 500,
  "convenience_stores": 5,
  "latitude": 24.98,
  "longitude": 121.54
}
```

Example response:

```json
{
  "predicted_house_price_per_unit_area": 42.03
}
```

## Running Airflow

Start the Airflow services:

```bash
docker compose up -d --build
```

Open the Airflow interface:

http://localhost:8080

## Experiment Tracking

MLflow is used to track model configurations, metrics, and trained model artifacts.

## Author

House Price Prediction Pipeline Project