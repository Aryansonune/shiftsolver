"""Tests for the typed schema and the independent verifier (no OR-Tools needed)."""

import pandas as pd
import pytest
from pydantic import ValidationError

from shiftsolver.schema import (
    BudgetCap,
    Demand,
    MaxHours,
    MinRest,
    PreferOff,
    Problem,
    RequireStaff,
    Staff,
    Unavailable,
    demand_from_headcount,
)
from shiftsolver.verify import roster_cost, unmet_preferences, verify

SHIFTS = {"morning": (6, 14), "evening": (14, 22)}


def make(constraints=None, demand=None, staff=("A", "B", "C")):
    return Problem(
        staff=[Staff(id=s, hourly_rate=100) for s in staff],
        shifts=SHIFTS,
        demand=demand if demand is not None else [Demand(day=0, shift="morning", required=1)],
        constraints=constraints or [],
    )


def test_ids_are_assigned_and_unique():
    p = make([Unavailable(staff="A", day=1), Unavailable(staff="B", day=1)])
    assert [c.id for c in p.constraints] == ["unavailable#1", "unavailable#2"]


def test_unknown_staff_or_shift_rejected():
    with pytest.raises(ValidationError):
        make([Unavailable(staff="ZZZ", day=1)])
    with pytest.raises(ValidationError):
        make([Unavailable(staff="A", day=1, shift="night")])
    with pytest.raises(ValidationError):
        make(demand=[Demand(day=0, shift="night", required=1)])


def test_bad_values_rejected():
    with pytest.raises(ValidationError):
        Unavailable(staff="A", day=9)
    with pytest.raises(ValidationError):
        MaxHours(hours=0)
    with pytest.raises(ValidationError):
        PreferOff(staff="A", day=1, weight=99)


def test_constraints_parse_from_json_by_kind():
    p = Problem.model_validate(
        {
            "staff": [{"id": "A"}],
            "shifts": SHIFTS,
            "demand": [],
            "constraints": [{"kind": "budget_cap", "amount": 5000}],
        }
    )
    assert isinstance(p.constraints[0], BudgetCap)


def test_rest_gap():
    p = make()
    assert p.rest_gap("evening", "morning") == 8  # ends 22:00, next starts 06:00
    assert p.rest_gap("morning", "morning") == 16


def test_verify_accepts_valid_roster():
    p = make([MaxHours(hours=40), MinRest(hours=8)])
    assert verify(p, {("A", 0, "morning")}) == []


def test_verify_catches_each_rule():
    p = make(
        [
            Unavailable(staff="A", day=0, shift="morning"),
            MaxHours(staff="B", hours=8),
            MinRest(hours=11),
            RequireStaff(day=2, shift="evening", count=2),
            BudgetCap(amount=1000),
        ],
        demand=[Demand(day=0, shift="morning", required=2)],
    )
    roster = {
        ("A", 0, "morning"),  # unavailable
        ("B", 0, "evening"),  # B: 8h
        ("B", 1, "morning"),  # B: 16h total > 8; rest gap 8h < 11h
        ("C", 2, "evening"),  # only 1 of 2 required
    }
    text = " | ".join(verify(p, roster))
    assert "unavailable#1" in text
    assert "max_hours#2" in text
    assert "min_rest#3" in text
    assert "require_staff#4" in text
    assert "budget_cap#5" in text
    assert "coverage:0:morning" in text  # needs 2, only A (and B evening doesn't count)


def test_verify_catches_double_shift_in_one_day():
    p = make()
    out = verify(p, {("A", 0, "morning"), ("A", 0, "evening")})
    assert any("2 shifts" in v for v in out)


def test_cost_and_unmet_preferences():
    p = make([PreferOff(staff="A", day=0)])
    roster = {("A", 0, "morning"), ("B", 1, "evening")}
    assert roster_cost(p, roster) == 2 * 8 * 100
    assert unmet_preferences(p, roster) == ["prefer_off#1"]
    assert unmet_preferences(p, {("B", 1, "evening")}) == []


def test_demand_from_headcount():
    frame = pd.DataFrame(
        {
            "date": [pd.Timestamp("2013-01-01").date(), pd.Timestamp("2013-01-02").date()],
            "shift": ["morning", "evening"],
            "required": [3, 4],
        }
    )
    demand, first = demand_from_headcount(frame)
    assert first.isoformat() == "2013-01-01"
    assert [(d.day, d.shift, d.required) for d in demand] == [(0, "morning", 3), (1, "evening", 4)]
