import pandas as pd


def preprocess_features(df):
    """Fill missing numeric values with median and one-hot encode categoricals."""
    df = df.fillna(df.median(numeric_only=True))
    df = pd.get_dummies(df, drop_first=True)
    return df
