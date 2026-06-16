import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

from src.config import TRAIN_PATH, MODEL_PATH
from src.preprocessing import preprocess_features


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=['SalePrice'])
    X = df.drop(['SalePrice', 'Id'], axis=1, errors='ignore')
    y = df['SalePrice']
    X = preprocess_features(X)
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
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
