from fastapi import FastAPI
from joblib import load
import pandas as pd

app = FastAPI()
model = load('model.joblib')

@app.post("/predict")
def predict(data: dict):
    # Convert the input data to a DataFrame
    input_df = pd.DataFrame([data])
    
    # Make predictions using the loaded model
    prediction = model.predict(input_df)
    
    # Return the prediction as a JSON response
    return {"prediction": prediction.tolist()}