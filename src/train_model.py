
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Set MLflow tracking location
mlflow.set_tracking_uri("sqlite:///mlflow.db")
# 2. Create or select an MLflow experiment
mlflow.set_experiment("House Price Prediction")

# 3. Load the prepared training and testing datasets
train_data = pd.read_csv("data/processed/train.csv")
test_data = pd.read_csv("data/processed/test.csv")

# 4. Separate input features and target variable
target = "Y house price of unit area"

X_train = train_data.drop(columns=[target])
y_train = train_data[target]

X_test = test_data.drop(columns=[target])
y_test = test_data[target]

# 5. Define three model configurations
experiments = [
    {"n_estimators": 50, "max_depth": 5},
    {"n_estimators": 100, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 15}
]

# 6. Train and evaluate each model
for i, params in enumerate(experiments, start=1):

    print(f"\nTraining Model {i}")
    print("Parameters:", params)

    model = RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=42
    )

    model.fit(X_train, y_train)

    # Make predictions using testing data
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)

    rmse = mean_squared_error(y_test, predictions) ** 0.5

    r2 = r2_score(y_test, predictions)

    # 7. Record experiment in MLflow
    with mlflow.start_run(run_name=f"Random_Forest_{i}"):

        mlflow.log_param("n_estimators", params["n_estimators"])
        mlflow.log_param("max_depth", params["max_depth"])
        mlflow.log_param("random_state", 42)

        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # Save trained model in MLflow
        mlflow.sklearn.log_model(
    model,
    name="model",
    serialization_format="cloudpickle"
)

        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

print("\nALL THREE EXPERIMENTS COMPLETED!")
