import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.train import load_data, main, DATA_DIR, TRAIN_PATH, MODEL_PATH


@pytest.fixture
def sample_csv(tmp_path):
    """Create a minimal CSV file that mirrors the training data schema."""
    df = pd.DataFrame({
        "Id": [1, 2, 3, 4, 5],
        "OverallQual": [7, 6, 8, 5, 7],
        "YearBuilt": [2003, 1976, 2001, 1990, 2005],
        "GrLivArea": [1710, 1262, 2198, 1427, 1800],
        "TotalBsmtSF": [856, 0, 966, 0, 900],
        "FullBath": [2, 1, 2, 1, 2],
        "BedroomAbvGr": [3, 2, 4, 3, 3],
        "SalePrice": [200000, 150000, 250000, 120000, 210000],
    })
    path = tmp_path / "train.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def sample_csv_with_missing(tmp_path):
    """CSV with some missing values and a missing SalePrice row."""
    df = pd.DataFrame({
        "Id": [1, 2, 3, 4, 5],
        "OverallQual": [7, 6, None, 5, 7],
        "YearBuilt": [2003, None, 2001, 1990, 2005],
        "GrLivArea": [1710, 1262, 2198, 1427, 1800],
        "TotalBsmtSF": [856, 0, 966, 0, None],
        "FullBath": [2, 1, 2, 1, 2],
        "BedroomAbvGr": [3, 2, 4, 3, 3],
        "SalePrice": [200000, 150000, None, 120000, 210000],
    })
    path = tmp_path / "train_missing.csv"
    df.to_csv(path, index=False)
    return str(path)



class TestLoadData:
    def test_returns_features_and_target(self, sample_csv):
        X, y = load_data(sample_csv)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)

    def test_drops_saleprice_from_features(self, sample_csv):
        X, y = load_data(sample_csv)
        assert "SalePrice" not in X.columns

    def test_drops_id_from_features(self, sample_csv):
        X, y = load_data(sample_csv)
        assert "Id" not in X.columns

    def test_target_values_match(self, sample_csv):
        X, y = load_data(sample_csv)
        expected = [200000, 150000, 250000, 120000, 210000]
        assert list(y) == expected

    def test_correct_number_of_rows(self, sample_csv):
        X, y = load_data(sample_csv)
        assert len(X) == 5
        assert len(y) == 5

    def test_handles_missing_values(self, sample_csv_with_missing):
        X, y = load_data(sample_csv_with_missing)
        # Row with missing SalePrice should be dropped
        assert len(X) == 4
        assert len(y) == 4
        # No NaN values should remain in X
        assert not X.isnull().any().any()

    def test_fills_missing_numeric_with_median(self, sample_csv_with_missing):
        X, y = load_data(sample_csv_with_missing)
        # All numeric columns should have no NaN after fillna
        for col in X.select_dtypes(include=[np.number]).columns:
            assert not X[col].isnull().any()

    def test_all_numeric_columns_preserved(self, sample_csv):
        X, y = load_data(sample_csv)
        # With all-numeric input, get_dummies is a no-op and all columns remain
        expected_cols = {"OverallQual", "YearBuilt", "GrLivArea", "TotalBsmtSF", "FullBath", "BedroomAbvGr"}
        assert set(X.columns) == expected_cols

    def test_feature_count(self, sample_csv):
        X, y = load_data(sample_csv)
        # 8 columns total minus Id and SalePrice = 6 features
        assert X.shape[1] == 6


class TestMain:
    def test_main_produces_model_file(self, monkeypatch, tmp_path):
        """Test that main() trains a model and saves it."""
        # Create a sample CSV
        df = pd.DataFrame({
            "Id": range(1, 21),
            "OverallQual": np.random.randint(1, 10, 20),
            "YearBuilt": np.random.randint(1950, 2020, 20),
            "GrLivArea": np.random.randint(800, 3000, 20),
            "TotalBsmtSF": np.random.randint(0, 2000, 20),
            "FullBath": np.random.randint(1, 4, 20),
            "BedroomAbvGr": np.random.randint(1, 6, 20),
            "SalePrice": np.random.randint(100000, 400000, 20),
        })
        csv_path = tmp_path / "train.csv"
        df.to_csv(csv_path, index=False)
        model_path = tmp_path / "model.joblib"

        monkeypatch.setattr("src.train.TRAIN_PATH", str(csv_path))
        monkeypatch.setattr("src.train.MODEL_PATH", str(model_path))

        main()
        assert model_path.exists()

    def test_main_prints_rmse(self, monkeypatch, tmp_path, capsys):
        """Test that main() prints RMSE output."""
        df = pd.DataFrame({
            "Id": range(1, 21),
            "OverallQual": np.random.randint(1, 10, 20),
            "YearBuilt": np.random.randint(1950, 2020, 20),
            "GrLivArea": np.random.randint(800, 3000, 20),
            "TotalBsmtSF": np.random.randint(0, 2000, 20),
            "FullBath": np.random.randint(1, 4, 20),
            "BedroomAbvGr": np.random.randint(1, 6, 20),
            "SalePrice": np.random.randint(100000, 400000, 20),
        })
        csv_path = tmp_path / "train.csv"
        df.to_csv(csv_path, index=False)
        model_path = tmp_path / "model.joblib"

        monkeypatch.setattr("src.train.TRAIN_PATH", str(csv_path))
        monkeypatch.setattr("src.train.MODEL_PATH", str(model_path))

        main()
        captured = capsys.readouterr()
        assert "Validation RMSE:" in captured.out
        assert "Model saved to" in captured.out
