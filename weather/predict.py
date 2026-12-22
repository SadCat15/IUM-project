import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from weather.data import TARGET_COLUMNS, add_date_features
from weather.model import TempRegressor
from weather.preprocessing import DataFormatter


def predict(directory, date, prcp_prev, snwd_prev, tmax_prev, tmin_prev):
    directory = Path(directory)
    frame = add_date_features(pd.DataFrame([{
        "DATE": date, "PRCP_prev": prcp_prev, "SNWD_prev": snwd_prev,
        "TMAX_prev": tmax_prev, "TMIN_prev": tmin_prev,
    }]))
    features = DataFormatter.load(directory).transform(frame)
    model = TempRegressor()
    model.load_state_dict(torch.load(directory / "model_tempreg.pth", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        values = model(torch.tensor(features.values, dtype=torch.float32))[0].tolist()
    return dict(zip(TARGET_COLUMNS, values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("build/artifacts"))
    parser.add_argument("--output", type=Path, default=Path("build/prediction.json"))
    parser.add_argument("--date", required=True)
    for name in ["prcp-prev", "snwd-prev", "tmax-prev", "tmin-prev"]:
        parser.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()
    result = predict(args.artifacts, args.date, args.prcp_prev, args.snwd_prev, args.tmax_prev, args.tmin_prev)
    content = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
