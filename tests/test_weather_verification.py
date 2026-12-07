import numpy as np
import pandas as pd
import pytest

from scripts import build_nino34, prepare_datasets
from src.weather_acc import fit_weather_climatology, weather_acc


def test_centered_acc_uses_training_slots_and_pools_each_seed():
    dates = pd.to_datetime(["2016-03-01 00:00", "2016-03-01 06:00",
                            "2017-03-01 00:00", "2017-03-01 06:00",
                            "2019-03-01 00:00", "2019-03-01 06:00"])
    climatology = fit_weather_climatology([259, 299, 261, 301, 450, 100], dates, "2018-12-31")
    base = np.tile([260., 300.], (3, 1))
    times = np.tile(dates[-2:].to_numpy(), (3, 1))
    forecast = np.array([[1., 13.], [2., 11.], [3., 12.]])
    observed = np.array([[3., 1.], [2., 2.], [1., 3.]])
    overall, leads = weather_acc(base + forecast, base + observed, times, climatology)
    assert overall == pytest.approx(-3 / np.sqrt(154 * 4))
    np.testing.assert_allclose(leads, [-1., -.5])
    overall, leads = weather_acc(base, base + observed, times, climatology)
    assert np.isnan(overall) and np.isnan(leads).all()
    with pytest.raises(ValueError, match="No training climatology"):
        weather_acc(base, base, times + np.timedelta64(1, "D"), climatology)


def test_nino_csv_aligns_by_month_and_rejects_bad_coverage(tmp_path):
    path = tmp_path / "nino.csv"
    dates = pd.to_datetime(["1980-01-31", "1980-02-01", "1980-03-01"])
    header = "Date,Anomaly\n"
    rows = ["1980-03-01,2", "1980-01-01,1", "1980-02-01,-1"]
    path.write_text(header + "\n".join(rows))
    np.testing.assert_array_equal(build_nino34.align_monthly(path, dates), [1, -1, 2])
    for bad_rows in (rows[:-1], rows + [rows[0]], rows[:-1] + ["1980-02-01,-99.99"]):
        path.write_text(header + "\n".join(bad_rows))
        with pytest.raises(ValueError, match="Duplicate|Missing"):
            build_nino34.align_monthly(path, dates)


def test_prepared_nino_requires_complete_finite_array(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_datasets, "OUT_DIR", tmp_path)
    path = tmp_path / "nino34_6hourly.npy"
    with pytest.raises(FileNotFoundError):
        prepare_datasets._load_nino34(3)
    for values in ([1., 2.], [1., np.nan, 3.], [1., -9999., 3.]):
        np.save(path, values)
        with pytest.raises(ValueError):
            prepare_datasets._load_nino34(3)
    np.save(path, [0., 1., 2.])
    np.testing.assert_array_equal(prepare_datasets._load_nino34(3), [0., 1., 2.])
