"""A ready-made problem built from the real forecast, used by the demos (and later the app)."""

from __future__ import annotations

import math

import pandas as pd

from shiftsolver.config import Settings
from shiftsolver.forecast import forecast_next_week, load_hourly, required_headcount
from shiftsolver.schema import (
    Constraint,
    MaxHours,
    MinRest,
    Problem,
    Staff,
    demand_from_headcount,
)

NAMES = [
    "Ananya", "Rohan", "Priya", "Arjun", "Meera", "Kabir", "Isha", "Vikram", "Neha", "Aditya",
    "Sneha", "Rahul", "Pooja", "Karan", "Divya", "Siddharth", "Riya", "Manish", "Tanvi", "Yash",
    "Kavya", "Harsh", "Nisha", "Varun", "Aarti", "Dev", "Simran", "Nikhil", "Shreya", "Aman",
]  # fmt: skip


def sample_forecast(cfg: Settings | None = None) -> pd.Series:
    """Hourly demand forecast for the 7 days after the end of the dataset."""
    cfg = cfg or Settings.from_env()
    return forecast_next_week(load_hourly(cfg.data_path), region=cfg.holiday_region)


def build_sample_problem(
    cfg: Settings | None = None,
    forecast: pd.Series | None = None,
    extra_constraints: list[Constraint] | None = None,
) -> Problem:
    """Forecast next week from the real dataset and wrap it in a problem with sensible defaults."""
    cfg = cfg or Settings.from_env()
    if forecast is None:
        forecast = sample_forecast(cfg)
    headcount = required_headcount(
        forecast,
        cfg.shifts,
        cfg.customers_per_staff_hour,
        cfg.min_staff_per_shift,
    )
    demand, start = demand_from_headcount(headcount)
    shifts_needed = int(headcount["required"].sum())
    n_staff = min(len(NAMES), math.ceil(shifts_needed / 4) + 2)  # about 4 shifts each, plus slack
    staff = [Staff(id=NAMES[i], hourly_rate=120 + 10 * (i % 5)) for i in range(n_staff)]
    return Problem(
        staff=staff,
        shifts=cfg.shifts,
        demand=demand,
        constraints=[MaxHours(hours=40), MinRest(hours=11), *(extra_constraints or [])],
        start_date=start,
    )


def busiest_slot(problem: Problem) -> tuple[int, str, int]:
    """(day, shift, required headcount) of the shift the forecast says is busiest."""
    top = max(problem.demand, key=lambda d: d.required)
    return top.day, top.shift, top.required
