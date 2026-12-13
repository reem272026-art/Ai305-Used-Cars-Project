"""Shared preprocessing used by the saved models.

The Task 3 classification pipelines were trained with a FunctionTransformer
that calls `clean_df`. Pickle stores only the function's name, so the same
function must exist when the model is loaded inside the Flask app.
"""
import numpy as np


def clean_df(df):
    """Same cleaning as Task 3: Price 0 -> missing, Mileage > 500,000 km -> missing."""
    df = df.copy()
    df["Price"] = df["Price"].replace(0, np.nan)
    df["Mileage"] = df["Mileage"].where(df["Mileage"] <= 500_000, np.nan)
    df["Negotiable"] = df["Negotiable"].astype(str)
    return df


def encode_regression(df, artifact):
    """Same encoding as Task 2: label codes learned on the training set (-1 if unseen), then scaling."""
    X = df[artifact["features"]].copy()
    for col in artifact["cat"]:
        X[col] = X[col].astype(str).map(artifact["encoders"][col]).fillna(-1).astype(int)
    return artifact["scaler"].transform(X)
