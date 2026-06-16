import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.joblib')

REQUIRED_TARGET = 'SalePrice'


def load_data(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Training data not found at {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Training file is empty: {path}")
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV {path}: {exc}") from exc

    if REQUIRED_TARGET not in df.columns:
        raise ValueError(
            f"Required column '{REQUIRED_TARGET}' is missing from {path}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[REQUIRED_TARGET])
    if df.empty:
        raise ValueError(
            f"No rows remain after dropping rows with missing '{REQUIRED_TARGET}'"
        )

    X = df.drop([REQUIRED_TARGET, 'Id'], axis=1, errors='ignore')
    y = df[REQUIRED_TARGET]
    X = X.fillna(X.median(numeric_only=True))
    X = pd.get_dummies(X, drop_first=True)
    return X, y


def main():
    logger.info("Loading training data from %s", TRAIN_PATH)
    X, y = load_data(TRAIN_PATH)
    logger.info("Loaded %d samples with %d features", len(X), X.shape[1])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    mse = mean_squared_error(y_val, preds)
    rmse = np.sqrt(mse)
    logger.info("Validation RMSE: %.2f", rmse)

    try:
        joblib.dump(model, MODEL_PATH)
    except OSError as exc:
        raise OSError(f"Failed to save model to {MODEL_PATH}: {exc}") from exc

    logger.info("Model saved to %s", MODEL_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Training failed")
        sys.exit(1)
