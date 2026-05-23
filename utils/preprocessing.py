import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    df = df.copy()

    df.drop_duplicates(inplace=True)

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].mean())

    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_columns(df):
    df = df.copy()
    encoders = {}

    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        encoders[col] = encoder

    return df, encoders


def create_risk_level(df):
    df = df.copy()

    def risk(row):
        if row["Flood_Occurred"] == 1 and row["Rainfall"] >= 150:
            return "High"
        elif row["Flood_Occurred"] == 1 or row["Rainfall"] >= 80:
            return "Medium"
        else:
            return "Low"

    df["Risk_Level"] = df.apply(risk, axis=1)
    return df