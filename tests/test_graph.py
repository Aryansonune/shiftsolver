"""LangGraph wiring tests. Skipped when LangGraph is not installed.

The solver is faked, so these check the graph itself: the pause, the resume, the routing.
"""

import pytest
from conftest import fake_solve

pytest.importorskip("langgraph")

from shiftsolver.graph import Scheduler  # noqa: E402
from shiftsolver.schema import Demand, Problem, Staff  # noqa: E402

SHIFTS = {"morning": (6, 14), "evening": (14, 22)}
DEMO_TEXT = (
    "Give 4 out of 5 staff members Saturday evening off, and require 3 staff on Saturday evening."
)


def make_problem():
    return Problem(
        staff=[Staff(id=f"S{i}", hourly_rate=100) for i in range(5)],
        shifts=SHIFTS,
        demand=[Demand(day=d, shift=sh, required=1) for d in range(7) for sh in SHIFTS],
    )


def test_graph_pauses_then_resumes():
    s = Scheduler(solve_fn=fake_solve)
    state = s.start(make_problem(), DEMO_TEXT)
    assert state["result"]["status"] == "INFEASIBLE"

    question = s.pending()
    assert question is not None
    assert [o["label"] for o in question["options"]] == ["A", "B"]
    assert question["conflict"]

    final = s.choose("A")
    assert s.pending() is None
    assert final["outcome"] == "SOLVED" and final["result"]["verified"]
    assert final["rounds"] == 1


def test_graph_cancel():
    s = Scheduler(solve_fn=fake_solve)
    s.start(make_problem(), DEMO_TEXT)
    final = s.choose("cancel")
    assert final["outcome"] == "CANCELLED" and s.pending() is None


def test_graph_without_a_conflict_never_pauses():
    s = Scheduler(solve_fn=fake_solve)
    state = s.start(make_problem(), "")
    assert s.pending() is None and state["outcome"] == "SOLVED"


def test_sessions_are_independent():
    a, b = Scheduler(solve_fn=fake_solve), Scheduler(solve_fn=fake_solve)
    a.start(make_problem(), DEMO_TEXT)
    b.start(make_problem(), "")
    assert a.pending() is not None and b.pending() is None


def test_graph_with_the_real_solver():
    pytest.importorskip("ortools")
    s = Scheduler()  # real CP-SAT solver and advisor
    s.start(make_problem(), DEMO_TEXT)
    question = s.pending()
    assert question is not None and question["options"]
    final = s.choose(question["options"][0]["label"])
    assert final["outcome"] == "SOLVED"
    assert final["result"]["verified"] and "0 Rule Violations" in final["result"]["badge"]
