"""Tests use a synthetic series ONLY as a test fixture; the project itself trains on the real
UCI hourly dataset (see scripts/download_data.py)."""

import numpy as np
import pandas as pd
import pytest

from shiftsolver.config import DEFAULT_SHIFTS, Settings
from shiftsolver.forecast import (
    MODEL_FEATURES,
    REQUIRED,
    WEEK,
    backtest,
    build_features,
    forecast_next_week,
    holiday_flags,
    required_headcount,
    to_hourly_series,
)


@pytest.fixture(scope="module")
def series() -> pd.Series:
    """14 weeks of hourly demand with daily/weekly cycles AND steady growth (like real data)."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-03-04", periods=WEEK * 14, freq="h")
    hours = np.asarray(idx.hour)
    daily = 60 + 50 * np.clip(np.sin((hours - 6) / 24 * 2 * np.pi), -0.3, 1)
    weekly = np.where(np.asarray(idx.day_of_week) >= 5, 1.4, 1.0)
    growth = np.linspace(1.0, 1.8, len(idx))
    noise = rng.normal(0, 10, len(idx))
    return pd.Series(np.clip(daily * weekly * growth + noise, 0, None), index=idx)


def test_settings_env(monkeypatch):
    monkeypatch.setenv("CUSTOMERS_PER_STAFF_HOUR", "25")
    assert Settings.from_env().customers_per_staff_hour == 25.0


def test_to_hourly_series_fills_gaps():
    idx = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 04:00"])
    out = to_hourly_series(pd.Series([10, 20, 50], index=idx))
    assert len(out) == 5
    assert not out.isna().any()


def test_holiday_flags():
    idx = pd.to_datetime(["2024-12-25 10:00", "2024-12-26 10:00"])
    assert list(holiday_flags(idx)) == [1, 0]


def test_holiday_regions(tmp_path):
    idx = pd.to_datetime(["2013-01-26 10:00", "2013-01-27 10:00"])
    csv = tmp_path / "days.csv"
    csv.write_text("date,name\n2013-01-27,Shop anniversary\n")
    assert list(holiday_flags(idx, str(csv))) == [0, 1]
    with pytest.raises(ValueError, match="Unknown holiday region"):
        holiday_flags(idx, "Mars")


def test_indian_holidays():
    pytest.importorskip("holidays")
    idx = pd.to_datetime(["2013-01-26 10:00", "2013-01-27 10:00", "2024-12-25 10:00"])
    assert list(holiday_flags(idx, "IN")) == [1, 0, 1]  # Republic Day, nothing, Christmas


def test_features_have_no_leakage(series):
    feats = build_features(series)
    t = series.index[WEEK * 5 + 7]
    assert feats.loc[t, "lag_168"] == series.loc[t - pd.Timedelta(hours=WEEK)]
    # level must only use data at least one week before t
    start = t - pd.Timedelta(hours=WEEK * 2 - 1)
    end = t - pd.Timedelta(hours=WEEK)
    assert feats.loc[t, "level"] == pytest.approx(series.loc[start:end].mean())


def test_future_rows_are_fully_known(series):
    """Every feature for the 168 future hours must be computable from history alone."""
    future = pd.date_range(series.index[-1] + pd.Timedelta("1h"), periods=WEEK, freq="h")
    feats = build_features(pd.concat([series, pd.Series(np.nan, index=future)]))
    assert not feats.loc[future, REQUIRED].isna().any().any()
    assert set(MODEL_FEATURES) <= set(feats.columns)


def test_model_beats_seasonal_naive(series):
    res = backtest(series, weeks=3, backend="sklearn")
    assert res.model_mae < res.naive_mae
    assert res.model_rmse < res.naive_rmse
    assert res.best_blend in (0.0, 0.25, 0.5, 0.75, 1.0)
    assert "seasonal-naive" in res.summary()


def test_forecast_shape_and_nonnegative(series):
    fc = forecast_next_week(series, backend="sklearn")
    assert len(fc) == WEEK
    assert fc.index[0] == series.index[-1] + pd.Timedelta("1h")
    assert (fc >= 0).all()


def test_blend_one_equals_naive(series):
    fc = forecast_next_week(series, backend="sklearn", blend=1.0)
    last_week = series.iloc[-WEEK:].to_numpy()
    assert np.allclose(fc.to_numpy(), last_week)


def test_required_headcount(series):
    fc = forecast_next_week(series, backend="sklearn")
    hc = required_headcount(fc, DEFAULT_SHIFTS, customers_per_staff_hour=40, min_staff=1)
    assert set(hc["shift"]) == {"morning", "evening"}
    assert len(hc) == 7 * 2
    assert (hc["required"] >= 1).all()
    assert (hc["required"] * 40 >= hc["peak_demand"]).all()
