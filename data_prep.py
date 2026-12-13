"Load, clean and prepare the Forest Fires data."
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "forestfires.csv"
FEATURES = ["X", "Y", "FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain_any", "summer", "weekend"]


def load_data():
    return pd.read_csv(DATA_PATH)


def clean_data(raw):
    "Remove exact duplicates (assumed double entries) and check for impossible values."
    df = raw.drop_duplicates().reset_index(drop=True)
    assert df.RH.between(0, 100).all()
    assert (df[["wind", "rain", "area"]] >= 0).all().all()
    assert df.X.between(1, 9).all() and df.Y.between(1, 9).all()
    return df


def add_features(df):
    df = df.copy()
    df["log_area"] = np.log1p(df.area)          # reduces the skew of the target
    df["large"] = (df.area > 5).astype(int)     # "large fire" flag
    df["summer"] = df.month.isin(["jun", "jul", "aug", "sep"]).astype(int)
    df["weekend"] = df.day.isin(["fri", "sat", "sun"]).astype(int)
    df["rain_any"] = (df.rain > 0).astype(int)  # rain is almost always 0
    return df


def expand_terms(df):
    "Features plus quadratic and interaction terms, for Ridge and Lasso."
    X = df[FEATURES].copy()
    X["temp_sq"] = X.temp ** 2
    X["wind_sq"] = X.wind ** 2
    X["temp_x_RH"] = X.temp * X.RH
    return X
