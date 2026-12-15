"""Advisor logic tests using a small fake solver, so they run without OR-Tools.

The fake says a problem is solvable when every (day, shift) has at least as many available staff
as it needs. The real solver is exercised in tests/test_advisor.py.
"""

from types import SimpleNamespace

from shiftsolver.advisor import (
    _headcount_moves,
    _hours_moves,
    _rest_moves,
    suggest_options,
    summarize_conflict,
)
from shiftsolver.schema import (
    BudgetCap,
    Demand,
    MaxHours,
    MinRest,
    Problem,
    RequireStaff,
    Staff,
    Unavailable,
)

SHIFTS = {"morning": (6, 14), "evening": (14, 22)}


def make(constraints, staff_n=5, required=1):
    return Problem(
        staff=[Staff(id=f"S{i}", hourly_rate=100) for i in range(staff_n)],
        shifts=SHIFTS,
        demand=[Demand(day=d, shift=sh, required=required) for d in range(7) for sh in SHIFTS],
        constraints=constraints,
    )


def fake_solve(problem, time_limit_s=0.0, find_core=True):
    need = {(dm.day, dm.shift): dm.required for dm in problem.demand}
    for c in problem.constraints:
        if c.kind == "require_staff":
            need[(c.day, c.shift)] = max(need.get((c.day, c.shift), 0), c.count)
    for (day, shift), n in need.items():
        away = {
            c.staff
            for c in problem.constraints
            if c.kind == "unavailable" and c.day == day and c.shift in (None, shift)
        }
        if len(problem.staff_ids) - len(away) < n:
            return SimpleNamespace(verified=False, objective=None, cost=None)
    total = sum(need.values())
    return SimpleNamespace(verified=True, objective=float(total), cost=100 * total)


def saturday_problem():
    constraints = [Unavailable(staff=f"S{i}", day=5, shift="evening") for i in range(4)]
    constraints.append(RequireStaff(day=5, shift="evening", count=3))
    return make(constraints)


def infeasible(problem, core):
    descriptions = {c.id: problem.describe(c) for c in problem.constraints}
    return SimpleNamespace(conflict_core=core, descriptions=descriptions)


def test_saturday_options_are_distinct_verified_and_ranked():
    p = saturday_problem()
    core = [c.id for c in p.constraints]
    options = suggest_options(p, infeasible(p, core), solve_fn=fake_solve)

    assert [o.label for o in options] == ["A", "B"]
    # people's time is offered before running short-staffed
    assert [o.kind for o in options] == ["unavailable", "headcount"]
    assert options[0].summary == "Ask S0 and S1 to work Sat evening despite being unavailable"
    assert options[1].summary == "Run Sat evening with 1 staff instead of 3"
    # the unavailable option removed exactly the 2 waived rules; the original is untouched
    away = [c for c in options[0].problem.constraints if c.kind == "unavailable"]
    assert len(away) == 2
    assert len(p.constraints) == 5
    assert all(o.result.verified for o in options)


def test_max_options_limits_the_list():
    p = saturday_problem()
    core = [c.id for c in p.constraints]
    options = suggest_options(p, infeasible(p, core), max_options=1, solve_fn=fake_solve)
    assert [o.label for o in options] == ["A"]


def test_no_option_when_nothing_helps():
    p = saturday_problem()

    def never(problem, time_limit_s=0.0, find_core=True):
        return SimpleNamespace(verified=False, objective=None, cost=None)

    core = [c.id for c in p.constraints]
    assert suggest_options(p, infeasible(p, core), solve_fn=never) == []


def test_budget_option_raises_cap_to_verified_cost():
    p = make([BudgetCap(amount=1)])
    options = suggest_options(p, infeasible(p, ["budget_cap#1"]), solve_fn=fake_solve)
    assert [o.kind for o in options] == ["budget_cap"]
    new_cap = options[0].problem.constraints[0].amount
    assert new_cap == options[0].result.cost == 1400
    assert p.constraints[0].amount == 1


def test_summarize_groups_unavailable_staff():
    p = saturday_problem()
    core = [c.id for c in p.constraints]
    lines = summarize_conflict(p, infeasible(p, core))
    assert "Require 3 staff Sat evening" in lines[0]
    assert lines[1] == "4 of 5 staff unavailable Sat evening: S0, S1, S2 and S3"


def test_summarize_collapses_many_coverage_rules():
    p = make([MaxHours(hours=16)])
    core = ["max_hours#1"] + [f"coverage:{d}:{sh}" for d in range(7) for sh in SHIFTS]
    descriptions = {"max_hours#1": "limit"} | {rid: rid for rid in core[1:]}
    lines = summarize_conflict(p, SimpleNamespace(conflict_core=core, descriptions=descriptions))
    assert lines[-1] == "... and 11 more forecast coverage requirements"
    assert len(lines) == 5


def test_move_generators_go_mildest_first():
    p = make([MinRest(hours=11), MaxHours(hours=16), RequireStaff(day=1, shift="morning", count=3)])
    rest, hours, _ = p.constraints

    assert [t for t, _ in _rest_moves(p, rest)] == [
        "Reduce the minimum rest between days from 11h to 8h"
    ]
    hours_texts = [t.split(" to ")[-1] for t, _ in _hours_moves(p, hours)]
    assert hours_texts == ["20h", "24h", "28h", "32h", "36h", "40h"]
    # forecast says 3, manager requires 5 -> the shift really needs 5; each step lowers both
    p2 = make([RequireStaff(day=2, shift="morning", count=5)], required=3)
    moves = list(_headcount_moves(p2, 2, "morning"))
    assert [text for text, _ in moves][0] == "Run Wed morning with 4 staff instead of 5"
    assert len(moves) == 5
    k2 = moves[2][1]  # 2 staff
    assert next(d for d in k2.demand if (d.day, d.shift) == (2, "morning")).required == 2
    assert k2.constraints[0].count == 2
    assert moves[4][1].constraints == []  # 0 staff: the requirement is dropped
    assert p2.constraints[0].count == 5  # original untouched
