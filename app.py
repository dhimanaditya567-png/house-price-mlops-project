from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load trained model
model = joblib.load("zoomcamp.pkl")

@app.get("/predict")
def home():
    return {"message": "Welcome to the House Price Prediction API!"}    
@app.post("/predict")

def predict(
    bedrooms: int,
    bathrooms: float,
    sqft_living: int,
    sqft_lot: int,
    floors: float,
    waterfront: int,
    view: int,
    condition: int,
    sqft_above: int,
    sqft_basement: int,
    yr_built: int,
    yr_renovated: int
):

    data = np.array([[
        bedrooms,
        bathrooms,
        sqft_living,
        sqft_lot,
        floors,
        waterfront,
        view,
        condition,
        sqft_above,
        sqft_basement,
        yr_built,
        yr_renovated
    ]])

    prediction = model.predict(data)

    return {
        "predicted_price": float(prediction[0])
    }