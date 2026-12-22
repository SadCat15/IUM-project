import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from weather.data import FEATURE_COLUMNS, TARGET_COLUMNS, prepare_data
from weather.model import TempRegressor
from weather.predict import predict
from weather.preprocessing import DataFormatter
from weather.train import train_model


class WeatherTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.raw = pd.DataFrame({
            "DATE": pd.date_range("2022-01-01", periods=21),
            "PRCP": np.arange(21, dtype=float), "SNWD": np.zeros(21),
            "TAVG": np.arange(21, dtype=float), "TMAX": np.arange(21) + 2.,
            "TMIN": np.arange(21) - 2.,
        })
        self.X_train, self.y_train, self.X_test, self.y_test = prepare_data(self.raw)

    def test_preparation(self):
        self.assertEqual(list(self.X_train.columns), FEATURE_COLUMNS)
        self.assertEqual(list(self.y_test.columns), TARGET_COLUMNS)
        self.assertEqual(len(self.X_test), 7)
        self.assertEqual(len(self.X_train), 13)
        self.assertEqual(self.X_test.iloc[0]["PRCP_prev"], 6.)
        self.assertFalse(self.X_train.isna().any().any())

    def test_missing_values(self):
        self.raw.loc[0, "TMIN"] = np.nan
        self.raw.loc[1, ["PRCP", "SNWD"]] = [np.nan, 2.]
        X_train, _, _, _ = prepare_data(self.raw)
        self.assertEqual(X_train.iloc[0]["TMIN_prev"], -1.)
        self.assertEqual(X_train.iloc[1]["PRCP_prev"], 0.)

    def test_scalers_and_roundtrip(self):
        formatter = DataFormatter().fit(self.X_train)
        scaled = formatter.transform(self.X_train)
        self.assertAlmostEqual(scaled["TMIN_prev"].mean(), 0.)
        self.assertAlmostEqual(scaled["day_of_year"].max(), 1.)
        with tempfile.TemporaryDirectory() as directory:
            formatter.save(directory)
            restored = DataFormatter.load(directory)
            pd.testing.assert_frame_equal(formatter.transform(self.X_test), restored.transform(self.X_test))

    def test_model_training_and_prediction(self):
        formatter = DataFormatter().fit(self.X_train)
        args = (formatter.transform(self.X_train).values, self.y_train.values,
                formatter.transform(self.X_test).values, self.y_test.values)
        model, metrics = train_model(*args, epochs=1, batch_size=4, seed=7)
        second, _ = train_model(*args, epochs=1, batch_size=4, seed=7)
        self.assertEqual(model(torch.zeros(2, 7)).shape, (2, 3))
        for first_param, second_param in zip(model.parameters(), second.parameters()):
            torch.testing.assert_close(first_param, second_param)
        self.assertEqual(set(metrics["per_target"]), set(TARGET_COLUMNS))
        self.assertTrue(np.isfinite(metrics["mse"]))
        with tempfile.TemporaryDirectory() as directory:
            formatter.save(directory)
            torch.save(model.state_dict(), Path(directory) / "model_tempreg.pth")
            prediction = predict(directory, "2022-01-08", 6., 0., 8., 4.)
            self.assertEqual(list(prediction), TARGET_COLUMNS)
            expected = model(torch.tensor(formatter.transform(self.X_test.iloc[[0]]).values, dtype=torch.float32))
            np.testing.assert_allclose(list(prediction.values()), expected.detach().numpy()[0])


if __name__ == "__main__":
    unittest.main()
