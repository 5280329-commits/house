import hashlib
import os
import sys

import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.joblib')

EXPECTED_MODEL_HASH = "aff54908380845dd590343f1bf88b016b73e16de9cdc5036f4fd0d1c97d1aeaf"


def _verify_model_integrity(path):
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    digest = sha256.hexdigest()
    if digest != EXPECTED_MODEL_HASH:
        raise RuntimeError(
            f"Model integrity check failed.\n"
            f"  Expected SHA-256: {EXPECTED_MODEL_HASH}\n"
            f"  Got:              {digest}\n"
            f"The model file may have been tampered with."
        )


def load_model():
    _verify_model_integrity(MODEL_PATH)
    return joblib.load(MODEL_PATH)


def _validate_input_path(path):
    if not os.path.isfile(path):
        print(f"Error: '{path}' is not an existing file.", file=sys.stderr)
        sys.exit(1)
    if not path.endswith('.csv'):
        print(f"Error: '{path}' does not appear to be a CSV file.", file=sys.stderr)
        sys.exit(1)


def predict(input_csv):
    _validate_input_path(input_csv)
    model = load_model()
    df = pd.read_csv(input_csv)
    # Apply same preprocessing as training
    df = df.fillna(df.median())
    df = pd.get_dummies(df, drop_first=True)
    preds = model.predict(df)
    return preds


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.predict <input_csv>")
        sys.exit(1)
    input_path = sys.argv[1]
    predictions = predict(input_path)
    for i, p in enumerate(predictions, 1):
        print(f"Row {i}: Predicted SalePrice = {p:.2f}")
