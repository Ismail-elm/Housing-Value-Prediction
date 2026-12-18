# Housing Value Prediction

Predicting the median house value of California districts from the public **California Housing** dataset (20,640 districts, 1990 census).

## Contents

| File | Purpose |
|---|---|
| `projet.ipynb` | Data exploration, preprocessing, model training and evaluation (scikit-learn) |
| `housing.csv` | Dataset: location, housing age, rooms, population, median income, ocean proximity, and the target `median_house_value` |
| `api.py` | FastAPI service exposing the model (`POST /predict`) |

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## Running the API

The API loads a trained model from `model.joblib`, which is not included in the repository. Train the model in `projet.ipynb`, then save it next to `api.py`:

```python
from joblib import dump
dump(model, "model.joblib")
```

Then start the API:

```bash
uvicorn api:app --reload
```

`POST /predict` takes a JSON object with the model's input features and returns `{"prediction": [...]}`.
