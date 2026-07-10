# Retail Demand Forecasting

## Overview

This project forecasts daily retail demand across multiple stores and products using machine learning. The objective is to build a scalable forecasting pipeline that can support inventory planning and demand optimization.

## Dataset

Store Item Demand Forecasting Challenge

The dataset contains:

- Date
- Store ID
- Item ID
- Daily Sales

## Project Structure

```
Retail-Demand-Forecasting/
│
├── data/
├── models/
├── notebooks/
├── outputs/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

## Features

Calendar-based features:

- Year
- Month
- Day
- Day of Week
- Week of Year
- Quarter
- Weekend Indicator

## Model

- XGBoost Regressor

## Evaluation

Metrics used:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Outputs

- Trained model
- Feature importance visualization
- Submission CSV

## Feature Importance

![Feature Importance](images/feature_importance.png)

## Installation

```bash
pip install -r requirements.txt
```

## Train

```bash
python src/train.py
```

## Predict

```bash
python src/predict.py
```

## Author

Morish Rana


## Future Improvements

- Implement recursive multi-step forecasting using lag features.
- Hyperparameter tuning with Optuna.
- Experiment with LightGBM and CatBoost.
- Deploy the model using FastAPI.
- Automate training and prediction pipeline.