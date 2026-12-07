#!/usr/bin/env python3
"""Convert Niño3.4 CSV to 6-hourly (piecewise constant), calendar-aligned.

Input:  data/nino34.anom.csv  — monthly Niño3.4 anomaly
Output: data/processed/nino34_6hourly.npy (65700 steps, leap-free grid)

The old implementation did ``np.repeat(monthly, 122)[:65700]`` — 122 steps
per month does not match real month lengths (28-31 days = 112-124 steps) nor
leap days, so the piecewise-constant series drifted off the ERA5 6-hourly
calendar (verified: 66% of steps held the wrong month's value).  We now map
each leap-free 6-hourly timestamp to its containing calendar month and take
that month's Niño3.4 value, which aligns perfectly with the A/B/C/D datasets.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data_common import leap_free_timestamps  # noqa: E402

# The on-disk file has historically been named "nina34.anom.csv" (sic);
# accept both spellings.
CSV_PATH = None
for _cand in ("data/nino34.anom.csv", "data/nina34.anom.csv",
              "data/processed/nino34.anom.csv", "data/processed/nina34.anom.csv"):
    _p = PROJECT_ROOT / _cand
    if _p.exists():
        CSV_PATH = _p
        break
OUT_DIR = PROJECT_ROOT / "data/processed"


def align_monthly(csv_path, timestamps):
    df = pd.read_csv(csv_path, skiprows=1, header=None, usecols=[0, 1])
    months = pd.DatetimeIndex(pd.to_datetime(df.iloc[:, 0])).to_period("M")
    monthly = pd.Series(df.iloc[:, 1].to_numpy(dtype=np.float32), index=months)
    slots = timestamps.to_period("M")
    required = slots.unique()
    monthly = monthly[monthly.index.isin(required)]
    if monthly.index.has_duplicates:
        raise ValueError("Duplicate Niño 3.4 month in the requested period")
    monthly = monthly.reindex(required)
    invalid = ~np.isfinite(monthly) | (monthly <= -99)
    if invalid.any():
        raise ValueError(f"Missing or invalid Niño 3.4 data for {monthly.index[invalid][0]}")
    return monthly.reindex(slots).to_numpy(dtype=np.float32)


def main():
    if CSV_PATH is None:
        raise SystemExit("Missing Niño 3.4 CSV. Supply data/nino34.anom.csv or data/nina34.anom.csv")
    ts = leap_free_timestamps()
    sixh = align_monthly(CSV_PATH, ts)

    print(f"6-hourly: {len(sixh)} steps "
          f"({ts[0]} → {ts[-1]})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "nino34_6hourly.npy", sixh)
    print(f"Saved to {OUT_DIR}/nino34_6hourly.npy")


if __name__ == "__main__":
    main()
