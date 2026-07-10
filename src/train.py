"""
Model training pipeline for Retail Demand Forecasting.
"""

from pathlib import Path
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor

from preprocessing import preprocess
from feature_engineering import FeatureEngineer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def train_model():

    train, test, submission = preprocess()

    engineer = FeatureEngineer()

    train = engineer.create_date_features(train)
   

    features = engineer.get_training_features()

    X = train[features]
    y = train["sales"]

    logging.info("Training samples : %s", len(train))
    logging.info("Number of features : %s", len(features))

    tscv = TimeSeriesSplit(n_splits=5)

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    mae_scores = []
    rmse_scores = []

    fold = 1



    for train_index, valid_index in tscv.split(X):

        logging.info("Training Fold %d", fold)

        X_train = X.iloc[train_index]
        X_valid = X.iloc[valid_index]

        y_train = y.iloc[train_index]
        y_valid = y.iloc[valid_index]

        model.fit(X_train, y_train)

        predictions = model.predict(X_valid)

        mae = mean_absolute_error(y_valid, predictions)
        rmse = np.sqrt(mean_squared_error(y_valid, predictions))

        mae_scores.append(mae)
        rmse_scores.append(rmse)

        logging.info("Fold %d MAE  : %.4f", fold, mae)
        logging.info("Fold %d RMSE : %.4f", fold, rmse)

        fold += 1

    logging.info("=" * 50)
    logging.info("Cross Validation Summary")
    logging.info("=" * 50)

    logging.info("Average MAE  : %.4f", np.mean(mae_scores))
    logging.info("Average RMSE : %.4f", np.mean(rmse_scores))

    logging.info("Training final model on complete dataset...")

    model.fit(X, y)

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "xgboost_model.pkl"

    joblib.dump(model, model_path)

    logging.info("Model saved to %s", model_path)

    importance = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))
    importance.plot(kind="barh")
    plt.title("Feature Importance")
    plt.tight_layout()

    figure_path = output_dir / "feature_importance.png"

    plt.savefig(figure_path)
    plt.close()

    logging.info("Feature importance plot saved to %s", figure_path)

    return model


if __name__ == "__main__":
    train_model()