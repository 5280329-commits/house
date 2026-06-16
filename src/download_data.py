import os
import subprocess
import sys
import zipfile
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def download_kaggle_dataset():
    if (
        not os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json'))
        and 'KAGGLE_USERNAME' not in os.environ
    ):
        raise EnvironmentError(
            "Kaggle API credentials not found. "
            "Place kaggle.json in ~/.kaggle/ or set KAGGLE_USERNAME/KAGGLE_KEY "
            "environment variables."
        )

    try:
        os.makedirs('data', exist_ok=True)
    except OSError as exc:
        raise OSError(f"Failed to create data directory: {exc}") from exc

    dataset = "competitions/house-prices-advanced-regression-techniques"
    logger.info("Downloading %s...", dataset)

    try:
        subprocess.run(
            [
                'kaggle', 'competitions', 'download',
                '-c', 'house-prices-advanced-regression-techniques',
                '-p', 'data',
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        raise EnvironmentError(
            "The 'kaggle' CLI tool is not installed. "
            "Install it with: pip install kaggle"
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Kaggle download failed (exit code {exc.returncode}): "
            f"{exc.stderr.strip() or exc.stdout.strip()}"
        ) from exc

    zip_path = os.path.join('data', 'house-prices-advanced-regression-techniques.zip')
    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"Download completed but expected zip file not found at {zip_path}"
        )

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data')
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"Downloaded file is not a valid zip archive: {exc}"
        ) from exc

    try:
        os.remove(zip_path)
    except OSError as exc:
        logger.warning("Could not remove zip file %s: %s", zip_path, exc)

    logger.info("Dataset downloaded and extracted to data/")


if __name__ == '__main__':
    try:
        download_kaggle_dataset()
    except Exception:
        logger.exception("Dataset download failed")
        sys.exit(1)
