import os
import tempfile
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
import joblib
from sklearn.ensemble import RandomForestRegressor

from src.predict import load_model, predict, MODEL_PATH


@pytest.fixture
def trained_model(tmp_path):
    """Create and save a simple trained model."""
    X_train = pd.DataFrame({
        "OverallQual": [7, 6, 8, 5, 7, 9, 4, 6],
        "YearBuilt": [2003, 1976, 2001, 1990, 2005, 2010, 1960, 1985],
        "GrLivArea": [1710, 1262, 2198, 1427, 1800, 2500, 1000, 1500],
        "TotalBsmtSF": [856, 0, 966, 0, 900, 1200, 500, 700],
        "FullBath": [2, 1, 2, 1, 2, 3, 1, 2],
        "BedroomAbvGr": [3, 2, 4, 3, 3, 4, 2, 3],
    })
    y_train = np.array([200000, 150000, 250000, 120000, 210000, 350000, 90000, 160000])
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    return str(model_path)


@pytest.fixture
def sample_input_csv(tmp_path):
    """Create a sample input CSV for prediction."""
    df = pd.DataFrame({
        "OverallQual": [7, 5],
        "YearBuilt": [2003, 1990],
        "GrLivArea": [1710, 1427],
        "TotalBsmtSF": [856, 0],
        "FullBath": [2, 1],
        "BedroomAbvGr": [3, 3],
    })
    path = tmp_path / "input.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def sample_input_csv_with_missing(tmp_path):
    """CSV with missing values for prediction."""
    df = pd.DataFrame({
        "OverallQual": [7, None],
        "YearBuilt": [2003, 1990],
        "GrLivArea": [None, 1427],
        "TotalBsmtSF": [856, 0],
        "FullBath": [2, 1],
        "BedroomAbvGr": [3, 3],
    })
    path = tmp_path / "input_missing.csv"
    df.to_csv(path, index=False)
    return str(path)


class TestLoadModel:
    def test_loads_model_successfully(self, trained_model, monkeypatch):
        monkeypatch.setattr("src.predict.MODEL_PATH", trained_model)
        model = load_model()
        assert isinstance(model, RandomForestRegressor)

    def test_raises_on_missing_model(self, tmp_path, monkeypatch):
        nonexistent = str(tmp_path / "nonexistent.joblib")
        monkeypatch.setattr("src.predict.MODEL_PATH", nonexistent)
        with pytest.raises(FileNotFoundError):
            load_model()


class TestPredict:
    def test_returns_numpy_array(self, trained_model, sample_input_csv, monkeypatch):
        monkeypatch.setattr("src.predict.MODEL_PATH", trained_model)
        preds = predict(sample_input_csv)
        assert isinstance(preds, np.ndarray)

    def test_prediction_count_matches_input(self, trained_model, sample_input_csv, monkeypatch):
        monkeypatch.setattr("src.predict.MODEL_PATH", trained_model)
        preds = predict(sample_input_csv)
        assert len(preds) == 2

    def test_predictions_are_positive(self, trained_model, sample_input_csv, monkeypatch):
        monkeypatch.setattr("src.predict.MODEL_PATH", trained_model)
        preds = predict(sample_input_csv)
        assert all(p > 0 for p in preds)

    def test_handles_missing_values_in_input(self, trained_model, sample_input_csv_with_missing, monkeypatch):
        monkeypatch.setattr("src.predict.MODEL_PATH", trained_model)
        preds = predict(sample_input_csv_with_missing)
        assert len(preds) == 2
        assert not any(np.isnan(preds))

    def test_predictions_are_reasonable_range(self, trained_model, sample_input_csv, monkeypatch):
        monkeypatch.setattr("src.predict.MODEL_PATH", trained_model)
        preds = predict(sample_input_csv)
        # Predictions should be in a reasonable house price range
        for p in preds:
            assert 10000 < p < 1000000


class TestPredictCLI:
    def test_cli_no_args_exits(self, monkeypatch):
        """Running predict without arguments should exit with code 1."""
        import subprocess
        result = subprocess.run(
            ["python", "-m", "src.predict"],
            cwd="/home/ubuntu/repos/house",
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        assert "Usage:" in result.stdout

    def test_cli_with_csv_arg(self, trained_model, sample_input_csv, monkeypatch, tmp_path):
        """Running predict with a CSV arg should print predictions."""
        import subprocess
        import shutil

        # Copy model to the expected location
        expected_model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model.joblib"
        )
        shutil.copy2(trained_model, expected_model_path)

        result = subprocess.run(
            ["python", "-m", "src.predict", sample_input_csv],
            cwd="/home/ubuntu/repos/house",
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "Predicted SalePrice" in result.stdout
        # Should have predictions for 2 rows
        assert "Row 1:" in result.stdout
        assert "Row 2:" in result.stdout
