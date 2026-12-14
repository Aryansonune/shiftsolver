"""Solver tests. Skipped automatically when OR-Tools is not installed."""

import random

import pytest

pytest.importorskip("ortools")

from shiftsolver.schema import (  # noqa: E402
    BudgetCap,
    Demand,
    MaxHours,
    MinRest,
    PreferOff,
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


def test_feasible_roster_is_verified():
    p = make(constraints=[MaxHours(hours=40), MinRest(hours=11)])
    r = solve(p)
    assert r.status in ("OPTIMAL", "FEASIBLE")
    assert r.violations == []
    assert r.verified
    assert "0 Rule Violations" in r.badge()
    # exactly the required coverage: minimum cost means no over-staffing
    assert len(r.assignments) == 7 * 2 * 2


def test_conflict_is_infeasible_and_names_the_rules():
    """The live-demo scenario: 4 of 5 staff off Saturday evening, but 3 required."""
    sat, evening = 5, "evening"
    constraints = [Unavailable(staff=f"S{i}", day=sat, shift=evening) for i in range(4)]
    constraints.append(RequireStaff(day=sat, shift=evening, count=3))
    p = make(staff_n=5, required=1, constraints=constraints)
    r = solve(p)
    assert r.status == "INFEASIBLE"
    assert not r.solved
    require_id = next(c.id for c in p.constraints if c.kind == "require_staff")
    unavailable_ids = {c.id for c in p.constraints if c.kind == "unavailable"}
    assert require_id in r.conflict_core
    # 5 staff, need 3 present => exactly 3 of the 4 unavailability rules are needed for the clash,
    # and nothing else (the conflict is minimal: coverage rules are not part of it)
    assert len(unavailable_ids & set(r.conflict_core)) == 3
    assert len(r.conflict_core) == 4
    assert all(rid in r.descriptions for rid in r.conflict_core)


def test_preference_is_granted_when_there_is_slack():
    p = make(staff_n=8, required=2, constraints=[PreferOff(staff="S0", day=2, weight=10)])
    r = solve(p)
    assert r.verified
    assert not any(s == "S0" and d == 2 for s, d, _ in r.assignments)
    assert r.unmet_preferences == []


def test_budget_cap_below_minimum_cost_is_infeasible():
    min_cost = 7 * 2 * 2 * 8 * 100  # required headcount x shift hours x rate
    ok = solve(make(constraints=[BudgetCap(amount=min_cost)]))
    assert ok.verified and ok.cost == min_cost
    bad = solve(make(constraints=[BudgetCap(amount=min_cost - 1)]))
    assert bad.status == "INFEASIBLE"
    assert any(rid.startswith("budget_cap") for rid in bad.conflict_core)


def test_max_hours_is_respected():
    # 28 shifts needed at 16h per person (2 shifts each) => 14 people minimum; use 16.
    r = solve(make(staff_n=16, constraints=[MaxHours(hours=16)]))
    assert r.verified
    hours = {}
    for s, _, _ in r.assignments:
        hours[s] = hours.get(s, 0) + 8
    assert max(hours.values()) <= 16


@pytest.mark.parametrize("seed", range(25))
def test_property_every_solved_roster_has_zero_violations(seed):
    """Random problems: whenever the solver says a roster exists, the independent checker must find
    no violated rule; whenever it says INFEASIBLE, it must name at least one rule."""
    rng = random.Random(seed)
    n = rng.randint(4, 8)
    constraints = []
    for _ in range(rng.randint(0, 6)):
        constraints.append(
            Unavailable(
                staff=f"S{rng.randrange(n)}",
                day=rng.randrange(7),
                shift=rng.choice([None, "morning", "evening"]),
            )
        )
    constraints.append(MaxHours(hours=rng.choice([16, 24, 32, 40])))
    constraints.append(MinRest(hours=rng.choice([0, 8, 11])))
    if rng.random() < 0.5:
        shift = rng.choice(list(SHIFTS))
        constraints.append(RequireStaff(day=rng.randrange(7), shift=shift, count=rng.randint(1, 4)))
    if rng.random() < 0.3:
        constraints.append(PreferOff(staff=f"S{rng.randrange(n)}", day=rng.randrange(7)))
    p = make(staff_n=n, required=rng.randint(1, 3), constraints=constraints)

    r = solve(p, time_limit_s=5)
    if r.status == "UNKNOWN":
        pytest.skip("solver hit its time limit without a proof either way")
    if r.solved:
        assert r.violations == [], r.violations
    else:
        assert r.status == "INFEASIBLE"
        assert r.conflict_core, "INFEASIBLE must name at least one conflicting rule"
