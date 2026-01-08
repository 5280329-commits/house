# House Price Prediction

This repository contains a simple data science project for predicting house prices using the classic **Kaggle House Prices: Advanced Regression Techniques** dataset.

## Overview
- Load and preprocess the data
- Train a regression model (RandomForestRegressor)
- Evaluate using RMSE
- Save the trained model for later predictions

## Project Structure
```
house_price_prediction/
├── data/                # Place the raw CSV files here (train.csv, test.csv)
├── src/
│   ├── __init__.py
│   ├── train.py        # Training script
│   ├── predict.py      # Inference script
│   └── download_data.py # Kaggle dataset download script
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation (this file)
```

## Getting Started
1. **Clone the repo** (or copy the folder).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Data Preparation**:
   - You can use the provided sample data in `data/train.csv`.
   - **OR** download the full Kaggle dataset:
     1. Set up your [Kaggle API credentials](https://github.com/Kaggle/kaggle-api#api-credentials).
     2. Run:
        ```bash
        python -m src.download_data
        ```
4. Run the training script:
   ```bash
   python -m src.train
   ```
5. The trained model will be saved as `model.joblib`.
6. Use `src.predict` to make predictions on new data.

## License
This project is provided for educational purposes and is MIT licensed.
