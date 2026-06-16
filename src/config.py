import os

_BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
DATA_DIR = os.path.join(_BASE_DIR, 'data')
TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
MODEL_PATH = os.path.join(_BASE_DIR, 'model.joblib')
