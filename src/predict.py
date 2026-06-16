import pandas as pd
import joblib
import os
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.joblib')


def load_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run 'python -m src.train' first to train and save a model."
        )

    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model from {MODEL_PATH}: {exc}"
        ) from exc


def predict(input_csv):
    if not os.path.isfile(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    model = load_model()

    try:
        df = pd.read_csv(input_csv)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Input CSV is empty: {input_csv}")
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV {input_csv}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Input CSV contains no data rows: {input_csv}")

    df = df.fillna(df.median(numeric_only=True))
    df = pd.get_dummies(df, drop_first=True)

    try:
        preds = model.predict(df)
    except ValueError as exc:
        raise ValueError(
            f"Feature mismatch between input data and trained model: {exc}"
        ) from exc

    return preds


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.predict <input_csv>")
        sys.exit(1)

    input_path = sys.argv[1]

    try:
        predictions = predict(input_path)
    except Exception:
        logger.exception("Prediction failed")
        sys.exit(1)

    for i, p in enumerate(predictions, 1):
        print(f"Row {i}: Predicted SalePrice = {p:.2f}")
