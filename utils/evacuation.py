import pandas as pd
from geopy.distance import geodesic


def load_shelters():
    return pd.read_csv("datasets/shelters.csv")


def find_nearest_shelters(user_lat, user_lon, top_n=3):
    shelters = load_shelters()

    distances = []

    for _, row in shelters.iterrows():
        shelter_location = (row["Latitude"], row["Longitude"])
        user_location = (user_lat, user_lon)

        distance_km = geodesic(user_location, shelter_location).km
        distances.append(distance_km)

    shelters["Distance_km"] = distances

    shelters = shelters.sort_values(by="Distance_km")

    return shelters.head(top_n)


def get_evacuation_message(risk):
    if risk == "High":
        return {
            "level": "Immediate Evacuation Required",
            "message": "Move people to the nearest safe shelter immediately. Avoid rivers, bridges, and low-lying areas.",
            "priority": "Children, elderly people, patients, and women should be evacuated first."
        }

    elif risk == "Medium":
        return {
            "level": "Prepare for Evacuation",
            "message": "Keep emergency bags ready and monitor rainfall/flood alerts.",
            "priority": "Move livestock, important documents, and valuables to safer places."
        }

    else:
        return {
            "level": "No Immediate Evacuation",
            "message": "No evacuation required right now. Continue monitoring weather updates.",
            "priority": "Stay alert."
        }