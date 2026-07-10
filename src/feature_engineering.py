"""
Feature engineering utilities for the Retail Demand Forecasting project.
"""

import pandas as pd


class FeatureEngineer:
    """
    Generate features for retail demand forecasting.
    """

    @staticmethod
    def create_date_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["day"] = df["date"].dt.day
        df["dayofweek"] = df["date"].dt.dayofweek
        df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
        df["quarter"] = df["date"].dt.quarter
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

        return df

    @staticmethod
    def create_lag_features(
        df: pd.DataFrame,
        lags=(1, 7, 30)
    ) -> pd.DataFrame:

        df = df.sort_values(["store", "item", "date"]).copy()

        for lag in lags:
            df[f"lag_{lag}"] = (
                df.groupby(["store", "item"])["sales"]
                .shift(lag)
            )

        return df

    @staticmethod
    def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        df["rolling_mean_7"] = (
            df.groupby(["store", "item"])["sales"]
            .transform(lambda x: x.shift(1).rolling(7).mean())
        )

        df["rolling_mean_30"] = (
            df.groupby(["store", "item"])["sales"]
            .transform(lambda x: x.shift(1).rolling(30).mean())
        )

        return df

    @staticmethod
    def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
        return df.fillna(0)

    @staticmethod
    def get_training_features():
      return [
        "store",
        "item",
        "year",
        "month",
        "day",
        "dayofweek",
        "weekofyear",
        "quarter",
        "is_weekend",
    ]
    


    @staticmethod
    def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create calendar-based features for inference data.
        """

        df = df.copy()

        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["day"] = df["date"].dt.day
        df["dayofweek"] = df["date"].dt.dayofweek
        df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
        df["quarter"] = df["date"].dt.quarter
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

        return df

    @staticmethod
    def create_history(history: pd.DataFrame) -> pd.DataFrame:
        """
        Sort historical observations.
        """

        history = history.sort_values(
            ["store", "item", "date"]
        ).reset_index(drop=True)

        return history    