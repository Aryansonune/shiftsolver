"""Typed problem and constraint objects.

Everything the solver accepts is validated here. Whatever produces constraints (a form, the
rule-based translator in Phase 4, or an LLM) must output these objects, so a mis-parsed message
fails loudly instead of silently producing a wrong roster.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NUM_DAYS = 7


class Staff(BaseModel):
    id: str = Field(min_length=1)
    hourly_rate: int = Field(default=150, ge=0, description="Rupees per hour")


class Demand(BaseModel):
    """Forecast-driven minimum headcount for one (day, shift)."""

    day: int = Field(ge=0, le=NUM_DAYS - 1)
    shift: str
    required: int = Field(ge=0)


class _Base(BaseModel):
    id: str = ""  # assigned automatically by Problem when left empty


# ----------------------------------------------------------------------- hard rules
class Unavailable(_Base):
    kind: Literal["unavailable"] = "unavailable"
    staff: str
    day: int = Field(ge=0, le=NUM_DAYS - 1)
    shift: str | None = None  # None = the whole day


class MaxHours(_Base):
    kind: Literal["max_hours"] = "max_hours"
    staff: str | None = None  # None = everyone
    hours: int = Field(gt=0)


class MinRest(_Base):
    """Minimum hours between the end of one shift and the start of the next day's shift."""

    kind: Literal["min_rest"] = "min_rest"
    hours: int = Field(ge=0, le=24)


class RequireStaff(_Base):
    kind: Literal["require_staff"] = "require_staff"
    day: int = Field(ge=0, le=NUM_DAYS - 1)
    shift: str
    count: int = Field(ge=1)


class BudgetCap(_Base):
    kind: Literal["budget_cap"] = "budget_cap"
    amount: int = Field(gt=0, description="Maximum weekly payroll in rupees")


# ----------------------------------------------------------------------- soft goals
class PreferOff(_Base):
    kind: Literal["prefer_off"] = "prefer_off"
    staff: str
    day: int = Field(ge=0, le=NUM_DAYS - 1)
    shift: str | None = None
    weight: int = Field(default=5, ge=1, le=10)


Constraint = Annotated[
    Unavailable | MaxHours | MinRest | RequireStaff | BudgetCap | PreferOff,
    Field(discriminator="kind"),
]
HARD_KINDS = {"unavailable", "max_hours", "min_rest", "require_staff", "budget_cap"}


class Problem(BaseModel):
    staff: list[Staff] = Field(min_length=1)
    shifts: dict[str, tuple[int, int]]
    demand: list[Demand]
    constraints: list[Constraint] = Field(default_factory=list)
    start_date: date | None = None

    # ------------------------------------------------------------------ validation
    @model_validator(mode="after")
    def _check(self) -> Problem:
        staff_ids = [s.id for s in self.staff]
        if len(set(staff_ids)) != len(staff_ids):
            raise ValueError("duplicate staff ids")
        for name, (a, b) in self.shifts.items():
            if not 0 <= a < b <= 24:
                raise ValueError(f"shift {name!r} must satisfy 0 <= start < end <= 24")
        seen = set()
        for dm in self.demand:
            if dm.shift not in self.shifts:
                raise ValueError(f"demand refers to unknown shift {dm.shift!r}")
            if (dm.day, dm.shift) in seen:
                raise ValueError(f"duplicate demand for day {dm.day} shift {dm.shift!r}")
            seen.add((dm.day, dm.shift))
        ids = set()
        for i, c in enumerate(self.constraints, start=1):
            staff = getattr(c, "staff", None)
            if staff is not None and staff not in staff_ids:
                raise ValueError(f"constraint refers to unknown staff {staff!r}")
            shift = getattr(c, "shift", None)
            if shift is not None and shift not in self.shifts:
                raise ValueError(f"constraint refers to unknown shift {shift!r}")
            if not c.id:
                c.id = f"{c.kind}#{i}"
            if c.id in ids:
                raise ValueError(f"duplicate constraint id {c.id!r}")
            ids.add(c.id)
        return self

    # --------------------------------------------------------------------- helpers
    @property
    def staff_ids(self) -> list[str]:
        return [s.id for s in self.staff]

    def rate(self, staff_id: str) -> int:
        return next(s.hourly_rate for s in self.staff if s.id == staff_id)

    def shift_hours(self, shift: str) -> int:
        a, b = self.shifts[shift]
        return b - a

    def rest_gap(self, first: str, second_next_day: str) -> int:
        """Hours between the end of `first` today and the start of `second` tomorrow."""
        return (24 - self.shifts[first][1]) + self.shifts[second_next_day][0]

    def day_label(self, day: int) -> str:
        if self.start_date is None:
            return DAY_NAMES[day]
        d = self.start_date + timedelta(days=day)
        return f"{DAY_NAMES[d.weekday()]} {d.day}/{d.month}"

    def describe(self, c: _Base) -> str:
        kind = getattr(c, "kind", "")
        if kind == "unavailable":
            return f"{c.staff} unavailable {self.day_label(c.day)} {c.shift or 'all day'}"
        if kind == "max_hours":
            return f"{c.staff or 'Everyone'}: at most {c.hours}h per week"
        if kind == "min_rest":
            return f"At least {c.hours}h rest between consecutive days' shifts"
        if kind == "require_staff":
            return f"Require {c.count} staff {self.day_label(c.day)} {c.shift}"
        if kind == "budget_cap":
            return f"Weekly payroll at most Rs {c.amount:,}"
        if kind == "prefer_off":
            return (
                f"{c.staff} prefers {self.day_label(c.day)} {c.shift or 'day'} off "
                f"(weight {c.weight})"
            )
        return c.id

    def describe_coverage(self, dm: Demand) -> str:
        return f"Forecast coverage: {self.day_label(dm.day)} {dm.shift} needs {dm.required}"


def demand_from_headcount(frame) -> tuple[list[Demand], date]:
    """Convert forecast.required_headcount() output into Demand objects (day 0 = first date)."""
    first = min(frame["date"])
    demand = [
        Demand(day=(row.date - first).days, shift=row.shift, required=int(row.required))
        for row in frame.itertuples()
    ]
    return demand, first
