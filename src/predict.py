import pandas as pd
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.joblib')

def load_model():
    return joblib.load(MODEL_PATH)

def predict(input_csv):
    model = load_model()
    df = pd.read_csv(input_csv)
    # Apply same preprocessing as training
    df = df.fillna(df.median())
    df = pd.get_dummies(df, drop_first=True)
    preds = model.predict(df)
    return preds

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -m src.predict <input_csv>")
        sys.exit(1)
    input_path = sys.argv[1]
    predictions = predict(input_path)
    for i, p in enumerate(predictions, 1):
        print(f"Row {i}: Predicted SalePrice = {p:.2f}")
