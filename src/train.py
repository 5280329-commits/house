import hashlib
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.joblib')

def load_data(path):
    df = pd.read_csv(path)
    # Simple preprocessing: drop rows with missing target, fill missing values
    df = df.dropna(subset=['SalePrice'])
    X = df.drop(['SalePrice', 'Id'], axis=1, errors='ignore')
    y = df['SalePrice']
    # Fill missing numeric values with median
    X = X.fillna(X.median())
    # For categorical columns, use one-hot encoding
    X = pd.get_dummies(X, drop_first=True)
    return X, y

def main():
    X, y = load_data(TRAIN_PATH)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    mse = mean_squared_error(y_val, preds)
    rmse = np.sqrt(mse)
    print(f"Validation RMSE: {rmse:.2f}")
    # Save the model
    joblib.dump(model, MODEL_PATH)
    sha256 = hashlib.sha256()
    with open(MODEL_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Model SHA-256: {sha256.hexdigest()}")
    print("Update EXPECTED_MODEL_HASH in src/predict.py with this hash.")

if __name__ == "__main__":
    main()
