"""
Data preprocessing utilities for the Retail Demand Forecasting project.
"""

from pathlib import Path
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


class DataLoader:
    """
    Load and preprocess the train and test datasets.
    """

    def __init__(self, data_dir: str = None):
        if data_dir is None:
            project_root = Path(__file__).resolve().parent.parent
            self.data_dir = project_root / "data"
        else:
            self.data_dir = Path(data_dir)

    def load_data(self):
        train_path = self.data_dir / "train.csv"
        test_path = self.data_dir / "test.csv"
        submission_path = self.data_dir / "sample_submission.csv"

        if not train_path.exists():
            raise FileNotFoundError(f"{train_path} not found")

        if not test_path.exists():
            raise FileNotFoundError(f"{test_path} not found")

        if not submission_path.exists():
            raise FileNotFoundError(f"{submission_path} not found")

        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        submission = pd.read_csv(submission_path)

        logging.info("Datasets loaded successfully.")

        return train, test, submission

    @staticmethod
    def convert_date(df: pd.DataFrame) -> pd.DataFrame:
        df["date"] = pd.to_datetime(df["date"])
        return df

    @staticmethod
    def check_missing_values(df: pd.DataFrame) -> pd.Series:
        return df.isnull().sum()

    @staticmethod
    def check_duplicates(df: pd.DataFrame) -> int:
        return df.duplicated().sum()

    @staticmethod
    def dataset_summary(df: pd.DataFrame) -> None:
        print("\nShape")
        print(df.shape)

        print("\nData Types")
        print(df.dtypes)

        print("\nMissing Values")
        print(df.isnull().sum())

        print("\nDuplicate Rows")
        print(df.duplicated().sum())

        print("\nStatistical Summary")
        print(df.describe(include="all"))


def preprocess():
    loader = DataLoader()

    train, test, submission = loader.load_data()

    train = loader.convert_date(train)
    test = loader.convert_date(test)

    logging.info("Train Shape: %s", train.shape)
    logging.info("Test Shape: %s", test.shape)

    return train, test, submission


if __name__ == "__main__":
    train_df, test_df, submission_df = preprocess()

    loader = DataLoader()

    loader.dataset_summary(train_df)