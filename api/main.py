
import mlflow
import mlflow.sklearn

from fastapi import FastAPI
from pydantic import BaseModel

# 1. Connect to MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Identify the best model selected earlier
model_uri = "runs:/a504c8c8455f495396a4d0553173c305/model"

# 3. Load the trained model
model = mlflow.sklearn.load_model(model_uri)

# 4. Create FastAPI application
app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting house prices using Machine Learning",
    version="1.0"
)

# 5. Define the input data
class HouseFeatures(BaseModel):
    transaction_date: float
    house_age: float
    distance_to_mrt: float
    convenience_stores: int
    latitude: float
    longitude: float

# 6. Create the prediction endpoint
@app.post("/predict")
def predict_price(house: HouseFeatures):

    input_data = [[
        house.transaction_date,
        house.house_age,
        house.distance_to_mrt,
        house.convenience_stores,
        house.latitude,
        house.longitude
    ]]

    prediction = model.predict(input_data)

    return {
        "predicted_house_price_per_unit_area": round(float(prediction[0]), 2)
    }

# 7. Test whether the API is running
@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}
