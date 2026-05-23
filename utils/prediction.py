import joblib
import pandas as pd


model = joblib.load("models/flood_model.pkl")


def predict_risk(rainfall, river_level, population):
    input_data = pd.DataFrame({
        "Rainfall": [rainfall],
        "River_Level": [river_level],
        "Population": [population]
    })

    prediction = model.predict(input_data)[0]
    return prediction

