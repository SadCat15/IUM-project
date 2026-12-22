import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["day_of_year", "sin_day", "cos_day", "PRCP_prev", "SNWD_prev", "TMAX_prev", "TMIN_prev"]
TARGET_COLUMNS = ["TAVG", "PRCP", "SNWD"]


def add_date_features(frame):
    frame = frame.copy()
    frame["DATE"] = pd.to_datetime(frame["DATE"])
    frame["day_of_year"] = frame["DATE"].dt.dayofyear
    angle = 2 * np.pi * frame["day_of_year"] / 365.25
    frame["sin_day"] = np.sin(angle)
    frame["cos_day"] = np.cos(angle)
    return frame


def clean_data(frame):
    frame = frame[["DATE", "PRCP", "SNWD", "TAVG", "TMAX", "TMIN"]].copy()
    frame["DATE"] = pd.to_datetime(frame["DATE"])
    frame = frame.sort_values("DATE").reset_index(drop=True)
    frame["SNWD"] = frame["SNWD"].fillna(0)
    frame["PRCP"] = frame["PRCP"].fillna(frame["PRCP"].mean()).where(
        ~ (frame["PRCP"].isna() & frame["SNWD"].ne(0)), 0
    )
    temperatures = ["TMIN", "TMAX"]
    frame[temperatures] = frame[temperatures].ffill().bfill()
    return frame


def prepare_data(frame):
    frame = add_date_features(clean_data(frame))
    for column in ["PRCP", "SNWD", "TMAX", "TMIN"]:
        frame[f"{column}_prev"] = frame[column].shift(1)
    frame = frame.dropna().reset_index(drop=True)
    week = (frame["DATE"].dt.day - 1) // 7 + 1
    year = (frame["DATE"].dt.year - 1) % 4 + 1
    test_mask = week == year
    train = frame.loc[~test_mask]
    test = frame.loc[test_mask]
    if train.empty or test.empty:
        raise ValueError("Training and test sets must both contain records")
    return train[FEATURE_COLUMNS], train[TARGET_COLUMNS], test[FEATURE_COLUMNS], test[TARGET_COLUMNS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("warsaw.csv"))
    parser.add_argument("--output", type=Path, default=Path("build/data"))
    args = parser.parse_args()
    datasets = prepare_data(pd.read_csv(args.input))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, dataset in zip(["X_train", "y_train", "X_test", "y_test"], datasets):
        dataset.to_csv(args.output / f"{name}.csv", index=False)
        print(f"{name}: {len(dataset)} records")


if __name__ == "__main__":
    main()

