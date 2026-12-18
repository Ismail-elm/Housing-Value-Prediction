# Housing Value Prediction

Predicting the median house value of California districts from the public **California Housing** dataset (20,640 districts, 1990 census).

## Contents

| File | Purpose |
|---|---|
| `projet.ipynb` | Data exploration, preprocessing pipeline, training and comparison of three models |
| `housing.csv` | Dataset: location, housing age, rooms, population, median income, ocean proximity, and the target `median_house_value` |
| `model.joblib` | Final model: a scikit-learn pipeline (preprocessing + Random Forest) |
| `api.py` | FastAPI service exposing the model |

## Results

Test set (20% of the districts), with a fixed random seed (`42`) so results are reproducible:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Random Forest** | **48,993** | **31,447** | **0.818** |
| Gradient Boosting | 56,715 | 38,655 | 0.756 |
| Linear Regression | 69,412 | 49,791 | 0.635 |

The best model is saved as a full pipeline: missing `total_bedrooms` values are imputed and `ocean_proximity` is one-hot encoded inside the model, so it takes raw data as input.

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

Running `projet.ipynb` from top to bottom retrains the models and regenerates `model.joblib`.

## Running the API

```bash
uvicorn api:app --reload
```

Interactive documentation is available at http://127.0.0.1:8000/docs.

| Endpoint | Description |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` |
| `POST /predict` | Predicts the median house value of a district |

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"longitude":-118.40,"latitude":34.07,"housing_median_age":35,"total_rooms":3000,"total_bedrooms":500,"population":1200,"households":450,"median_income":12.0,"ocean_proximity":"<1H OCEAN"}'
```

```json
{"median_house_value": 500001.0}
```

- `ocean_proximity` must be one of `<1H OCEAN`, `INLAND`, `NEAR BAY`, `NEAR OCEAN`.
- `total_bedrooms` is optional: if missing, it is imputed by the model.
- Invalid inputs (unknown category, negative values, missing fields) are rejected with a `422` error.
