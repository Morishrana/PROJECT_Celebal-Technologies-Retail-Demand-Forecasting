"""
Prediction pipeline for Retail Demand Forecasting.
"""

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import preprocess
from feature_engineering import FeatureEngineer


def main():

    train, test, submission = preprocess()

    engineer = FeatureEngineer()

    test = engineer.create_date_features(test)

    features = engineer.get_training_features()

    model_path = Path("models") / "xgboost_model.pkl"

    model = joblib.load(model_path)

    predictions = model.predict(test[features])

    submission["sales"] = predictions

    output_path = Path("outputs") / "submission.csv"

    submission.to_csv(output_path, index=False)

    print("\nSubmission file created successfully.")
    print(output_path)


if __name__ == "__main__":
    main()