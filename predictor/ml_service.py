
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "ml_models")

FEATURES = [
    "Length",
    "Diameter",
    "Height",
    "Whole_weight",
    "Shucked_weight",
    "Viscera_weight",
    "Shell_weight",
]

linear_model = joblib.load(
    os.path.join(MODEL_DIR, "linear_regression.joblib")
)

random_forest_model = joblib.load(
    os.path.join(MODEL_DIR, "random_forest.joblib")
)


def predict_age(values, model_name):
    data = pd.DataFrame([values], columns=FEATURES)

    if model_name == "linear":
        model = linear_model
    else:
        model = random_forest_model

    rings = float(model.predict(data)[0])
    age = rings + 1.5

    return round(rings, 2), round(age, 2)
