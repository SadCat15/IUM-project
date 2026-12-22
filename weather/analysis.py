"""Optional exploratory analysis corresponding to the notebook's plots."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from weather.data import clean_data


def save_plot(output, name):
    plt.tight_layout()
    plt.savefig(output / f"{name}.png")
    plt.close()


def analyze(frame, output):
    output.mkdir(parents=True, exist_ok=True)
    print(f"Records: {len(frame)}")
    print(frame.dtypes)
    print(f"Duplicates: {frame.duplicated().sum()}")
    print(f"Zero snow depth: {frame['SNWD'].eq(0).sum()}")
    for name, values in [("missing_percent", frame.isna().mean() * 100), ("unique_values", frame.nunique())]:
        plt.figure(figsize=(10, 6))
        values.plot.bar(title=name)
        save_plot(output, name)
    before = frame[["PRCP", "SNWD", "TAVG", "TMAX", "TMIN"]]
    after = clean_data(frame).drop(columns="DATE")
    for label, data in [("before", before), ("after", after)]:
        data.describe().to_csv(output / f"statistics_{label}.csv")
        for column in data.columns:
            plt.figure(figsize=(10, 6))
            data[column].plot.hist(bins=30, title=column)
            save_plot(output, f"{label}_{column}")
    plt.figure(figsize=(10, 6))
    sns.heatmap(before.corr(), annot=True, cmap="coolwarm")
    save_plot(output, "correlations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("warsaw.csv"))
    parser.add_argument("--output", type=Path, default=Path("build/analysis"))
    args = parser.parse_args()
    analyze(pd.read_csv(args.input), args.output)


if __name__ == "__main__":
    main()
