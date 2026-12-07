"""Score saved 6-hourly temperature forecasts using the paper's centered ACC."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.weather_acc import fit_weather_climatology, weather_acc


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Weather YAML with data paths and split")
    parser.add_argument("results", nargs="+", type=Path, help="One results directory per seed, for one horizon")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = cfg["data"]
    dates = pd.DatetimeIndex(np.load(ROOT / data["timestamps_path"], allow_pickle=True))
    values = np.load(ROOT / data["values_path"], mmap_mode="r")[:, data["target_index"]]
    climatology = fit_weather_climatology(values, dates, cfg["split"]["train_end"])
    horizon = cfg["dataset"]["horizon"]
    scores = []
    reference_times = None
    if len({d.resolve() for d in args.results}) != len(args.results):
        parser.error("Each results directory must appear only once")
    print(f"{'Overall ACC':>12}  {'Endpoint ACC':>12}  Results")
    for directory in args.results:
        times = np.load(directory / "test_target_timestamps.npy")
        obs = np.load(directory / "test_target.npy")
        pred = np.load(directory / "test_predict.npy")
        if times.ndim != 2 or times.shape[1] != horizon:
            raise ValueError(f"{directory}: expected {horizon} forecast leads")
        if reference_times is not None and not np.array_equal(reference_times, times):
            raise ValueError("The supplied runs have different verification timestamps")
        index = dates.get_indexer(times.ravel())
        if (index < 0).any() or obs.shape != times.shape or not np.allclose(
            obs, values[index].reshape(times.shape), atol=1e-4, rtol=0
        ):
            raise ValueError(f"{directory}: verification targets do not match the configured data")
        overall, by_lead = weather_acc(pred, obs, times, climatology)
        scores.append((overall, by_lead[-1]))
        print(f"{overall:12.6f}  {by_lead[-1]:12.6f}  {directory}")
        reference_times = times
    mean_overall, mean_endpoint = np.mean(scores, axis=0)
    print(f"{mean_overall:12.6f}  {mean_endpoint:12.6f}  Mean across runs")


if __name__ == "__main__":
    main()
