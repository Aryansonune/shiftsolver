"""Hourly demand forecaster with an honest backtest against a seasonal-naive baseline.

Design notes
------------
* Direct multi-step strategy: every lag feature is >= 168h (one week), so a whole week ahead can be
  predicted from history without feeding predictions back in. This also rules out leakage.
* The model predicts a RATIO: demand / recent weekly level. Tree models cannot extrapolate past
  the values seen in training, so a scale-free ratio copes with year-over-year growth.
* Holiday flags: US federal by default (the UCI data is from Washington DC), or India, or a CSV,
  for the target hour and for the
  same hour one week earlier (when last week was a holiday, "same as last week" is a bad guess).
* Uses LightGBM when installed, otherwise scikit-learn's HistGradientBoostingRegressor.
* The baseline is "same hour last week". We also report blends of model and baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

WEEK = 168
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # weight given to the seasonal-naive guess

MODEL_FEATURES = [
    "hour",
    "dow",
    "month",
    "is_weekend",
    "is_holiday",
    "lag_168_holiday",
    "r1",
    "r2",
    "r3",
    "r4",
    "mean_r",
    "growth",
]
REQUIRED = [*MODEL_FEATURES, "level", "lag_168"]


# ----------------------------------------------------------------------------- data
def load_hourly(path: str, demand_col: str = "cnt") -> pd.Series:
    """Load the UCI hour.csv (columns dteday, hr, cnt) into a gap-free hourly Series."""
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    return to_hourly_series(pd.Series(df[demand_col].to_numpy(), index=ts))


def to_hourly_series(s: pd.Series) -> pd.Series:
    """Sort, reindex to a complete hourly range and interpolate the (few) missing hours."""
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="first")]
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    return s.reindex(full).interpolate(limit_direction="both").astype(float).rename("demand")


# ------------------------------------------------------------------------ features
def holiday_dates(start: pd.Timestamp, end: pd.Timestamp, region: str = "US") -> pd.DatetimeIndex:
    """Holiday dates between start and end.

    region: "US" (federal holidays), "IN" (India, via the `holidays` package), or the path of
    a CSV file with a `date` column (one holiday per row) for any other calendar.
    """
    key = region.strip()
    if key.upper() == "US":
        return USFederalHolidayCalendar().holidays(start=start, end=end)
    if key.upper() in ("IN", "INDIA"):
        try:
            import holidays
        except ImportError as exc:  # pragma: no cover - holidays is a declared dependency
            raise RuntimeError("Indian holidays need the package: pip install holidays") from exc
        found = holidays.India(years=range(start.year, end.year + 1))
        return pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in found))
    if key.lower().endswith(".csv"):
        return pd.DatetimeIndex(pd.to_datetime(pd.read_csv(key)["date"])).normalize()
    raise ValueError(f"Unknown holiday region {region!r}: use 'US', 'IN' or a CSV file path.")


def holiday_flags(idx: pd.DatetimeIndex, region: str = "US") -> np.ndarray:
    """1 where the calendar day is a holiday in `region`, else 0."""
    days = idx.normalize()
    hol = holiday_dates(days.min(), days.max(), region)
    return np.asarray(days.isin(hol)).astype(int)


def build_features(series: pd.Series, region: str = "US") -> pd.DataFrame:
    """Calendar, holiday, lag and level features. `series` may extend into the future with NaN."""
    idx = series.index
    df = pd.DataFrame(index=idx)
    df["hour"] = idx.hour
    df["dow"] = idx.day_of_week
    df["month"] = idx.month
    df["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    df["is_holiday"] = holiday_flags(idx, region)
    df["lag_168_holiday"] = holiday_flags(idx - pd.Timedelta(hours=WEEK), region)

    for k in (1, 2, 3, 4):
        df[f"lag_{WEEK * k}"] = series.shift(WEEK * k)

    # Weekly level: mean of the 168 hours ending exactly one week before the target hour.
    df["level"] = series.rolling(WEEK).mean().shift(WEEK)
    base = df["level"] + 1.0
    for k in (1, 2, 3, 4):
        df[f"r{k}"] = df[f"lag_{WEEK * k}"] / base
    df["mean_r"] = df[["r1", "r2", "r3", "r4"]].mean(axis=1)
    df["growth"] = df["level"] / df["level"].shift(WEEK)
    return df


def make_model(backend: str = "auto"):
    """Gradient boosting regressor. backend: 'auto' | 'lightgbm' | 'sklearn'."""
    if backend in ("auto", "lightgbm"):
        try:
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=0, verbose=-1
            )
        except ImportError:
            if backend == "lightgbm":
                raise
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)


def _fit(train: pd.DataFrame, y: pd.Series, backend: str):
    model = make_model(backend)
    model.fit(train[MODEL_FEATURES], y.loc[train.index] / (train["level"] + 1.0))
    return model


def _predict(model, feats: pd.DataFrame) -> np.ndarray:
    ratio = model.predict(feats[MODEL_FEATURES])
    return np.clip(ratio * (feats["level"].to_numpy() + 1.0), 0, None)


# ---------------------------------------------------------------------- evaluation
def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(math.sqrt(np.mean((y - p) ** 2)))


@dataclass
class BacktestResult:
    folds: int
    backend: str
    mae_by_blend: dict[float, float] = field(default_factory=dict)
    rmse_by_blend: dict[float, float] = field(default_factory=dict)

    @property
    def model_mae(self) -> float:
        return self.mae_by_blend[0.0]

    @property
    def model_rmse(self) -> float:
        return self.rmse_by_blend[0.0]

    @property
    def naive_mae(self) -> float:
        return self.mae_by_blend[1.0]

    @property
    def naive_rmse(self) -> float:
        return self.rmse_by_blend[1.0]

    @property
    def mae_improvement_pct(self) -> float:
        return 100.0 * (self.naive_mae - self.model_mae) / self.naive_mae

    @property
    def best_blend(self) -> float:
        """Weight on the naive guess with the lowest backtest MAE (0 = pure model)."""
        return min(self.mae_by_blend, key=self.mae_by_blend.get)

    def summary(self) -> str:
        best = self.best_blend
        best_gain = 100.0 * (self.naive_mae - self.mae_by_blend[best]) / self.naive_mae
        return (
            f"{self.backend} | folds={self.folds}\n"
            f"  seasonal-naive : MAE={self.naive_mae:.2f}  RMSE={self.naive_rmse:.2f}\n"
            f"  model only     : MAE={self.model_mae:.2f}  RMSE={self.model_rmse:.2f}  "
            f"({self.mae_improvement_pct:+.1f}% MAE vs naive)\n"
            f"  best blend     : naive weight={best:.2f}  MAE={self.mae_by_blend[best]:.2f}  "
            f"RMSE={self.rmse_by_blend[best]:.2f}  ({best_gain:+.1f}% MAE vs naive)"
        )


def backtest(
    series: pd.Series, weeks: int = 8, backend: str = "auto", region: str = "US"
) -> BacktestResult:
    """Expanding-window backtest: for each of the last `weeks` weeks, train on everything
    before that week and predict the whole week."""
    feats = build_features(series, region)
    valid = feats.dropna(subset=REQUIRED)
    n = len(series)
    ys, ps, ns = [], [], []
    name = ""
    for w in range(weeks, 0, -1):
        week_idx = series.index[n - w * WEEK : n - (w - 1) * WEEK]
        train = valid[valid.index < week_idx[0]]
        test = valid.loc[valid.index.isin(week_idx)]
        model = _fit(train, series, backend)
        name = type(model).__name__
        ys.append(series.loc[test.index].to_numpy())
        ps.append(_predict(model, test))
        ns.append(test["lag_168"].to_numpy())
    y, p, nv = map(np.concatenate, (ys, ps, ns))
    res = BacktestResult(folds=weeks, backend=name)
    for wgt in BLEND_WEIGHTS:
        blend = (1 - wgt) * p + wgt * nv
        res.mae_by_blend[wgt] = mae(y, blend)
        res.rmse_by_blend[wgt] = rmse(y, blend)
    return res


# ------------------------------------------------------------------------ forecasting
def forecast_next_week(
    series: pd.Series, backend: str = "auto", blend: float = 0.0, region: str = "US"
) -> pd.Series:
    """Train on all history and predict the 168 hours after the last timestamp.

    blend: weight (0..1) on the seasonal-naive guess; 0 = pure model.
    """
    future_idx = pd.date_range(series.index[-1] + pd.Timedelta("1h"), periods=WEEK, freq="h")
    extended = pd.concat([series, pd.Series(np.nan, index=future_idx)])
    feats = build_features(extended, region)
    train = feats.loc[series.index].dropna(subset=REQUIRED)
    model = _fit(train, series, backend)
    future = feats.loc[future_idx]
    pred = (1 - blend) * _predict(model, future) + blend * future["lag_168"].to_numpy()
    return pd.Series(pred, index=future_idx, name="forecast")


# ----------------------------------------------------------------- demand -> headcount
def required_headcount(
    hourly_forecast: pd.Series,
    shifts: dict[str, tuple[int, int]],
    customers_per_staff_hour: float,
    min_staff: int = 1,
) -> pd.DataFrame:
    """Staff needed per (date, shift) = ceil(peak forecast hour in the shift / capacity per staff).

    Using the peak hour (not the mean) keeps the busiest hour of a shift covered.
    Returns columns: date, shift, peak_demand, required.
    """
    rows = []
    for date, day in hourly_forecast.groupby(hourly_forecast.index.date):
        for name, (a, b) in shifts.items():
            window = day[(day.index.hour >= a) & (day.index.hour < b)]
            if window.empty:
                continue
            peak = float(window.max())
            need = max(min_staff, math.ceil(peak / customers_per_staff_hour))
            rows.append({"date": date, "shift": name, "peak_demand": peak, "required": need})
    return pd.DataFrame(rows)
