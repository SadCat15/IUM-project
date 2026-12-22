import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from weather.data import TARGET_COLUMNS
from weather.model import TempRegressor
from weather.preprocessing import DataFormatter


def train_model(X_train, y_train, X_test, y_test, epochs=100, lr=0.001, batch_size=16, seed=42):
    if epochs <= 0 or lr <= 0 or batch_size <= 0:
        raise ValueError("epochs, lr and batch_size must be positive")
    torch.manual_seed(seed)
    model = TempRegressor()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(X_batch)
        print(f"Epoch {epoch + 1}/{epochs} - Train MSE: {total_loss / len(train_ds):.4f}")
    model.eval()
    with torch.no_grad():
        errors = model(torch.tensor(X_test, dtype=torch.float32)) - torch.tensor(y_test, dtype=torch.float32)
        metrics = {
            "mse": errors.square().mean().item(),
            "mae": errors.abs().mean().item(),
            "per_target": {
                target: {"mse": errors[:, i].square().mean().item(), "mae": errors[:, i].abs().mean().item()}
                for i, target in enumerate(TARGET_COLUMNS)
            },
        }
    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("build/data"))
    parser.add_argument("--output", type=Path, default=Path("build/artifacts"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    X_train, y_train, X_test, y_test = [pd.read_csv(args.data / f"{name}.csv") for name in ["X_train", "y_train", "X_test", "y_test"]]
    formatter = DataFormatter().fit(X_train)
    hyperparameters = dict(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)
    model, metrics = train_model(formatter.transform(X_train).values, y_train[TARGET_COLUMNS].values,
                                 formatter.transform(X_test).values, y_test[TARGET_COLUMNS].values, **hyperparameters)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "model_tempreg.pth")
    formatter.save(args.output)
    metrics["hyperparameters"] = hyperparameters
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
