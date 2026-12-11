import mlflow.sklearn
import mlflow
from mlflow.tracking import MlflowClient

# 1. Connect to the MLflow database
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Create MLflow client
client = MlflowClient()

# 3. Find our experiment
experiment = client.get_experiment_by_name(
    "House Price Prediction"
)

# 4. Retrieve all completed runs
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.MAE ASC"]
)

# 5. Select the best model
best_run = runs[0]
# Save the selected model
model_uri = f"runs:/{best_run.info.run_id}/model"

mlflow.sklearn.load_model(model_uri)

print("\nSelected model URI:", model_uri)

print("\nBEST MODEL SELECTED")
print("-------------------")

print("Run ID:", best_run.info.run_id)
print("MAE:", best_run.data.metrics["MAE"])
print("RMSE:", best_run.data.metrics["RMSE"])
print("R2:", best_run.data.metrics["R2"])

print("\nBest model parameters:")
print(best_run.data.params)
