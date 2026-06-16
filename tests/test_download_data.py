import os
import sys
from unittest.mock import patch, MagicMock

import pytest

from src.download_data import download_kaggle_dataset


class TestDownloadKaggleDataset:
    def test_exits_when_no_credentials(self, tmp_path, monkeypatch):
        """Should exit with error if no Kaggle credentials are found."""
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(tmp_path / ".kaggle" / "kaggle.json"))
        monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
        monkeypatch.delenv("KAGGLE_KEY", raising=False)
        with pytest.raises(SystemExit) as exc_info:
            download_kaggle_dataset()
        assert exc_info.value.code == 1

    def test_prints_error_when_no_credentials(self, tmp_path, monkeypatch, capsys):
        """Should print informative error about credentials."""
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(tmp_path / ".kaggle" / "kaggle.json"))
        monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
        monkeypatch.delenv("KAGGLE_KEY", raising=False)
        with pytest.raises(SystemExit):
            download_kaggle_dataset()
        captured = capsys.readouterr()
        assert "Kaggle API credentials not found" in captured.out

    def test_proceeds_with_kaggle_json(self, tmp_path, monkeypatch):
        """Should attempt download when kaggle.json exists."""
        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text('{"username":"test","key":"test"}')
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(kaggle_json))

        mock_run = MagicMock()
        monkeypatch.setattr("subprocess.run", mock_run)
        monkeypatch.chdir(tmp_path)

        download_kaggle_dataset()
        mock_run.assert_called_once()

    def test_proceeds_with_env_vars(self, tmp_path, monkeypatch):
        """Should attempt download when KAGGLE_USERNAME env var is set."""
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(tmp_path / "nonexistent"))
        monkeypatch.setenv("KAGGLE_USERNAME", "testuser")
        monkeypatch.setenv("KAGGLE_KEY", "testkey")

        mock_run = MagicMock()
        monkeypatch.setattr("subprocess.run", mock_run)
        monkeypatch.chdir(tmp_path)

        download_kaggle_dataset()
        mock_run.assert_called_once()

    def test_creates_data_directory(self, tmp_path, monkeypatch):
        """Should create data directory if it doesn't exist."""
        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text('{"username":"test","key":"test"}')
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(kaggle_json))

        mock_run = MagicMock()
        monkeypatch.setattr("subprocess.run", mock_run)
        monkeypatch.chdir(tmp_path)

        download_kaggle_dataset()
        assert (tmp_path / "data").exists()

    def test_handles_subprocess_error(self, tmp_path, monkeypatch):
        """Should exit on subprocess CalledProcessError."""
        import subprocess

        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text('{"username":"test","key":"test"}')
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(kaggle_json))

        mock_run = MagicMock(side_effect=subprocess.CalledProcessError(1, "kaggle"))
        monkeypatch.setattr("subprocess.run", mock_run)
        monkeypatch.chdir(tmp_path)

        with pytest.raises(SystemExit) as exc_info:
            download_kaggle_dataset()
        assert exc_info.value.code == 1

    def test_extracts_zip_file(self, tmp_path, monkeypatch):
        """Should extract zip file after download."""
        import zipfile

        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text('{"username":"test","key":"test"}')
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(kaggle_json))
        monkeypatch.chdir(tmp_path)

        # Create a fake zip file at the expected location
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        zip_path = data_dir / "house-prices-advanced-regression-techniques.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("train.csv", "Id,SalePrice\n1,100000\n")

        mock_run = MagicMock()
        monkeypatch.setattr("subprocess.run", mock_run)

        download_kaggle_dataset()

        # Zip should be extracted and removed
        assert not zip_path.exists()
        assert (data_dir / "train.csv").exists()

    def test_handles_missing_zip_after_download(self, tmp_path, monkeypatch, capsys):
        """Should print message when zip file is not found after download."""
        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text('{"username":"test","key":"test"}')
        monkeypatch.setattr(os.path, "expanduser", lambda x: str(kaggle_json))
        monkeypatch.chdir(tmp_path)

        mock_run = MagicMock()
        monkeypatch.setattr("subprocess.run", mock_run)

        download_kaggle_dataset()
        captured = capsys.readouterr()
        assert "zip file not found" in captured.out
