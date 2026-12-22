import pickle
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler, StandardScaler

from weather.data import FEATURE_COLUMNS


class DataFormatter:
    standard_columns = ["TMIN_prev", "TMAX_prev"]
    normalize_columns = ["PRCP_prev", "SNWD_prev", "day_of_year"]

    def __init__(self):
        self.standardizer = StandardScaler()
        self.normalizer = MinMaxScaler()

    def fit(self, features):
        self.standardizer.fit(features[self.standard_columns])
        self.normalizer.fit(features[self.normalize_columns])
        return self

    def transform(self, features):
        result = features[FEATURE_COLUMNS].astype(float).copy()
        result[self.standard_columns] = self.standardizer.transform(result[self.standard_columns])
        result[self.normalize_columns] = self.normalizer.transform(result[self.normalize_columns])
        return result

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "standarizer.pkl").open("wb") as file:
            pickle.dump(self.standardizer, file)
        with (directory / "normalizer.pkl").open("wb") as file:
            pickle.dump(self.normalizer, file)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        formatter = cls()
        with (directory / "standarizer.pkl").open("rb") as file:
            formatter.standardizer = pickle.load(file)
        with (directory / "normalizer.pkl").open("rb") as file:
            formatter.normalizer = pickle.load(file)
        return formatter
