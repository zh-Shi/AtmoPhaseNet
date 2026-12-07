"""Centered temporal anomaly correlations for 6-hourly weather forecasts."""
import numpy as np
import pandas as pd


def _calendar_slots(dates):
    dates = pd.DatetimeIndex(dates)
    if dates.hasnans or not dates.equals(dates.floor("6h")):
        raise ValueError("Expected valid 00, 06, 12 or 18 UTC timestamps")
    # Month/day keys match March dates across leap and non-leap years.
    return (dates.month * 32 + dates.day) * 4 + dates.hour // 6


def fit_weather_climatology(values, timestamps, train_end):
    dates = pd.DatetimeIndex(timestamps)
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(dates),) or dates.hasnans or dates.has_duplicates:
        raise ValueError("Expected one target value per unique timestamp")
    train = dates <= pd.Timestamp(train_end)
    if not train.any() or not np.isfinite(values[train]).all():
        raise ValueError("Expected finite observations in the training period")
    return pd.Series(values[train]).groupby(_calendar_slots(dates[train])).mean()


def weather_acc(prediction, target, target_times, climatology):
    """Return overall (pooled pairs) and per-lead ACC for one trained seed."""
    pred, obs = (np.asarray(a, dtype=np.float64) for a in (prediction, target))
    times = np.asarray(target_times)
    if pred.ndim != 2 or not pred.size or pred.shape != obs.shape or times.shape != obs.shape:
        raise ValueError("Expected aligned [origin, lead] forecasts, targets and timestamps")
    if not np.isfinite(pred).all() or not np.isfinite(obs).all():
        raise ValueError("Nonfinite forecast or target")
    reference = climatology.reindex(_calendar_slots(times.ravel())).to_numpy().reshape(obs.shape)
    if not np.isfinite(reference).all():
        raise ValueError("No training climatology for one or more verification slots")
    a, b = pred - reference, obs - reference

    def centered_pearson(axis):
        x = a - a.mean(axis=axis)
        y = b - b.mean(axis=axis)
        denom = np.sqrt(np.sum(x*x, axis=axis) * np.sum(y*y, axis=axis))
        result = np.full_like(denom, np.nan)
        varies = (np.ptp(a, axis=axis) > 0) & (np.ptp(b, axis=axis) > 0)
        return np.divide(np.sum(x*y, axis=axis), denom, out=result, where=varies & (denom > 0))

    return float(centered_pearson(None)), centered_pearson(0)
