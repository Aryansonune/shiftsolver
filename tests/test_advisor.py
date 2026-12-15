"""Advisor tests against the real CP-SAT solver. Skipped when OR-Tools is not installed."""

import pytest

pytest.importorskip("ortools")

from shiftsolver.advisor import suggest_options, summarize_conflict  # noqa: E402
from shiftsolver.schema import (  # noqa: E402
    BudgetCap,
    Demand,
    MaxHours,
    Problem,
    RequireStaff,
    Staff,
    Unavailable,
)
from shiftsolver.solver import solve  # noqa: E402

SHIFTS = {"morning": (6, 14), "evening": (14, 22)}


def make(staff_n=6, required=2, constraints=None, rate=100):
    demand = [Demand(day=d, shift=sh, required=required) for d in range(7) for sh in SHIFTS]
    return Problem(
        staff=[Staff(id=f"S{i}", hourly_rate=rate) for i in range(staff_n)],
        shifts=SHIFTS,
        demand=demand,
        constraints=constraints or [],
    )


def test_saturday_demo_gets_verified_options():
    """4 of 5 staff off Saturday evening but 3 required -> options that really work."""
    constraints = [Unavailable(staff=f"S{i}", day=5, shift="evening") for i in range(4)]
    constraints.append(RequireStaff(day=5, shift="evening", count=3))
    p = make(staff_n=5, required=1, constraints=constraints)
    r = solve(p)
    assert r.status == "INFEASIBLE"

    options = suggest_options(p, r)
    assert {o.kind for o in options} == {"headcount", "unavailable"}
    assert [o.label for o in options] == ["A", "B"][: len(options)]
    for o in options:
        assert o.result.verified
        # adopting the option really gives a valid roster, checked from scratch
        again = solve(o.problem)
        assert again.verified
    assert len(p.constraints) == 5  # the original problem was not modified


def test_conflict_summary_is_short():
    constraints = [Unavailable(staff=f"S{i}", day=5, shift="evening") for i in range(4)]
    constraints.append(RequireStaff(day=5, shift="evening", count=3))
    p = make(staff_n=5, required=1, constraints=constraints)
    lines = summarize_conflict(p, solve(p))
    assert len(lines) == 2
    assert any("unavailable Sat evening" in line for line in lines)


def test_hour_limit_conflict_offers_a_higher_limit():
    # 28 shifts of 8h over 8 people needs 4 shifts each = 32h; a 16h cap is impossible.
    p = make(staff_n=8, constraints=[MaxHours(hours=16)])
    r = solve(p)
    assert r.status == "INFEASIBLE"
    options = suggest_options(p, r)
    hours = [o for o in options if o.kind == "max_hours"]
    assert hours and hours[0].problem.constraints[0].hours == 32


def test_budget_conflict_offers_a_higher_cap():
    min_cost = 7 * 2 * 2 * 8 * 100
    p = make(constraints=[BudgetCap(amount=min_cost - 1)])
    r = solve(p)
    assert r.status == "INFEASIBLE"
    options = suggest_options(p, r)
    budget = [o for o in options if o.kind == "budget_cap"]
    assert budget and budget[0].problem.constraints[0].amount == min_cost
    assert budget[0].result.verified


def test_find_core_false_skips_conflict_search():
    p = make(constraints=[BudgetCap(amount=1)])
    r = solve(p, find_core=False)
    assert r.status == "INFEASIBLE"
    assert r.conflict_core == []
