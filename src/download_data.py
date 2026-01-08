import os
import subprocess
import sys

def download_kaggle_dataset():
    # Ensure Kaggle config is likely to exist or provided via environment
    if not os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json')) and 'KAGGLE_USERNAME' not in os.environ:
        print("Error: Kaggle API credentials not found.")
        print("Please place kaggle.json in ~/.kaggle/ or set KAGGLE_USERNAME/KAGGLE_KEY environment variables.")
        sys.exit(1)

    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)

    # Use Kaggle CLI to download the dataset
    dataset = "competitions/house-prices-advanced-regression-techniques"
    print(f"Downloading {dataset}...")
    
    try:
        subprocess.run([
            'kaggle', 'competitions', 'download', '-c', 'house-prices-advanced-regression-techniques',
            '-p', 'data'
        ], check=True)
        
        # Unzip the downloaded file
        import zipfile
        zip_path = os.path.join('data', 'house-prices-advanced-regression-techniques.zip')
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall('data')
            os.remove(zip_path)
            print("Dataset downloaded and extracted to data/")
        else:
            print("Download completed but zip file not found. Check the data/ directory.")
            
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e}")
        sys.exit(1)

if __name__ == '__main__':
    download_kaggle_dataset()
