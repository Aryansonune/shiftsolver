"""Backtest the forecaster on the real dataset and print next week's headcount.

Run: python scripts/run_forecast.py            (after scripts/download_data.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

from shiftsolver.config import Settings
from shiftsolver.forecast import backtest, forecast_next_week, load_hourly, required_headcount


def main() -> int:
    cfg = Settings.from_env()
    if not Path(cfg.data_path).exists():
        print(f"{cfg.data_path} not found. Run: python scripts/download_data.py")
        return 1
    series = load_hourly(cfg.data_path)
    print(f"Loaded {len(series):,} hourly rows: {series.index[0]} -> {series.index[-1]}")
    res = backtest(series, weeks=cfg.backtest_weeks, region=cfg.holiday_region)
    print("Backtest:", res.summary())
    blend = res.best_blend
    print(f"\nUsing naive weight {blend:.2f} for the forecast below.\n")
    fc = forecast_next_week(series, blend=blend, region=cfg.holiday_region)
    hc = required_headcount(fc, cfg.shifts, cfg.customers_per_staff_hour, cfg.min_staff_per_shift)
    print(hc.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
