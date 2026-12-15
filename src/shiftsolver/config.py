"""Project configuration: plain dataclass, overridable by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Shift windows as (start_hour, end_hour), end exclusive, within one day.
DEFAULT_SHIFTS: dict[str, tuple[int, int]] = {
    "morning": (6, 14),
    "evening": (14, 22),
}


@dataclass(frozen=True)
class Settings:
    data_path: str = "data/raw/hour.csv"
    # Manager-set policy, NOT learned: how many customers one staff member can serve per hour.
    customers_per_staff_hour: float = 40.0
    min_staff_per_shift: int = 1
    backtest_weeks: int = 8
    holiday_region: str = "US"  # "US", "IN" or the path of a CSV with a `date` column
    shifts: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_SHIFTS))

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            data_path=os.environ.get("DATA_PATH", cls.data_path),
            customers_per_staff_hour=float(
                os.environ.get("CUSTOMERS_PER_STAFF_HOUR", cls.customers_per_staff_hour)
            ),
            min_staff_per_shift=int(os.environ.get("MIN_STAFF_PER_SHIFT", cls.min_staff_per_shift)),
            backtest_weeks=int(os.environ.get("BACKTEST_WEEKS", cls.backtest_weeks)),
            holiday_region=os.environ.get("HOLIDAY_REGION", cls.holiday_region),
        )
