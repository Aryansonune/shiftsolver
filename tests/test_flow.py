"""Workflow logic tests with a fake solver: they run without OR-Tools or LangGraph."""

from conftest import fake_solve

from shiftsolver.flow import MAX_ROUNDS, initial_state, make_flow, run_reference
from shiftsolver.schema import Demand, Problem, Staff

SHIFTS = {"morning": (6, 14), "evening": (14, 22)}
DEMO_TEXT = (
    "Give 4 out of 5 staff members Saturday evening off, and require 3 staff on Saturday evening."
)


def make_problem(staff_n=5, required=1):
    return Problem(
        staff=[Staff(id=f"S{i}", hourly_rate=100) for i in range(staff_n)],
        shifts=SHIFTS,
        demand=[Demand(day=d, shift=sh, required=required) for d in range(7) for sh in SHIFTS],
    )


def run(text, answers, suggest_fn=None, staff_n=5):
    """Run the workflow; `answers` is what the manager says each time they are asked."""
    asked = []
    queue = list(answers)

    def ask(payload):
        asked.append(payload)
        return queue.pop(0)

    flow = make_flow(fake_solve, ask, suggest_fn)
    final = run_reference(flow, initial_state(make_problem(staff_n), text))
    return final, asked


def test_clean_problem_solves_without_asking():
    final, asked = run("", [])
    assert final["outcome"] == "SOLVED" and asked == []
    assert final["result"]["verified"] and final["rounds"] == 0
    assert final["history"][0] == "No messages to translate"


def test_demo_conflict_is_resolved_after_the_manager_chooses():
    final, asked = run(DEMO_TEXT, ["A"])
    assert final["outcome"] == "SOLVED"
    assert final["rounds"] == 1 and final["result"]["verified"]

    # the manager saw the conflict and verified options before anything changed
    assert len(asked) == 1
    labels = [o["label"] for o in asked[0]["options"]]
    assert labels == ["A", "B"]
    assert "4 of 5 staff unavailable Sat evening" in asked[0]["conflict"][-1]

    # translator output is kept for display, and the history tells the whole story
    assert any("require 3 staff" in line for line in final["parse_report"])
    assert final["history"][0] == "Understood 2 of 2 messages"
    assert [h.split(":")[0] for h in final["history"][1:]] == [
        "Solve 1",
        "Offered 2 verified options",
        "Chose A",
        "Solve 2",
    ]


def test_the_other_option_also_resolves():
    final, _ = run(DEMO_TEXT, ["B"])
    assert final["outcome"] == "SOLVED"
    assert any("Run Sat evening with 1 staff instead of 3" in h for h in final["history"])


def test_answers_are_case_insensitive():
    final, _ = run(DEMO_TEXT, ["a"])
    assert final["outcome"] == "SOLVED"


def test_cancel_and_unknown_answers_stop_without_changing_the_rules():
    for answer in ("cancel", "Z", ""):
        final, _ = run(DEMO_TEXT, [answer])
        assert final["outcome"] == "CANCELLED"
        assert final["rounds"] == 0
        assert final["result"]["status"] == "INFEASIBLE"


def test_no_options_ends_cleanly():
    final, asked = run(DEMO_TEXT, [], suggest_fn=lambda problem, view: [])
    assert final["outcome"] == "NO_OPTIONS" and asked == []
    assert final["options"] == []


def test_round_limit_prevents_endless_loops():
    """An option that changes nothing keeps the problem infeasible; the loop must still stop."""
    from shiftsolver.advisor import Option
    from shiftsolver.schema import Problem as P

    def useless(problem, view):
        same = P.model_validate(problem.model_dump(mode="json"))
        return [Option("A", "headcount", "does nothing", same, fake_solve(same))]

    final, asked = run(DEMO_TEXT, ["A"] * 10, suggest_fn=useless)
    assert final["outcome"] == "UNRESOLVED"
    assert final["rounds"] == MAX_ROUNDS == len(asked)


def test_unparsed_messages_are_reported_but_do_not_block():
    final, _ = run("Ananya cannot work Friday\nS0 cannot work Monday night", [])
    assert final["history"][0] == "Understood 0 of 2 messages"  # 'Ananya' is not on this roster
    assert final["outcome"] == "SOLVED"
    assert any(line.startswith("SKIP") for line in final["parse_report"])


def test_state_is_plain_json_data():
    import json

    final, _ = run(DEMO_TEXT, ["A"])
    json.dumps(final)  # a checkpointer must be able to store it
