"""The scheduling workflow as plain Python functions (no LangGraph import).

    text -> translate -> solve --verified--> done
                          |
                     INFEASIBLE
                          v
                       advise -> choose (the manager decides) -> apply -> solve again ...

Each step takes the current state (a dict of plain JSON-friendly values, so a checkpointer can
store it) and returns the keys it changes. `graph.py` wires the same functions into LangGraph and
passes `interrupt` as the `ask` function, so the pause for the manager's decision is a real
LangGraph interrupt. `run_reference` runs the identical steps in a loop, which is how the logic is
tested without LangGraph.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from shiftsolver.advisor import suggest_options, summarize_conflict
from shiftsolver.schema import Problem
from shiftsolver.translate import apply as apply_rules
from shiftsolver.translate import explain, translate

MAX_ROUNDS = 4  # how many times the manager may be asked to resolve a conflict
CANCEL = "cancel"
State = dict[str, Any]


def problem_to_dict(problem: Problem) -> dict:
    return problem.model_dump(mode="json")


def result_to_dict(r) -> dict:
    return {
        "status": r.status,
        "assignments": [list(a) for a in r.assignments],
        "cost": r.cost,
        "objective": r.objective,
        "conflict_core": list(r.conflict_core),
        "descriptions": dict(r.descriptions),
        "violations": list(r.violations),
        "unmet_preferences": list(r.unmet_preferences),
        "solve_seconds": r.solve_seconds,
        "verified": r.verified,
        "badge": r.badge(),
    }


def _log(state: State, message: str) -> list[str]:
    return [*state.get("history", []), message]


@dataclass
class Flow:
    translate: Callable[[State], State]
    solve: Callable[[State], State]
    advise: Callable[[State], State]
    choose: Callable[[State], State]
    apply: Callable[[State], State]
    after_solve: Callable[[State], str]
    after_advise: Callable[[State], str]
    after_choose: Callable[[State], str]


def make_flow(solve_fn: Callable, ask_fn: Callable[[dict], Any], suggest_fn=None) -> Flow:
    """Build the steps.

    solve_fn(problem, time_limit_s=..., find_core=...) -> result with the SolveResult fields.
    ask_fn(payload) -> the manager's answer (LangGraph's `interrupt` in the real app).
    suggest_fn(problem, result_view) -> list of advisor Options (defaults to the real advisor).
    """
    if suggest_fn is None:

        def suggest_fn(problem, view):
            return suggest_options(problem, view, solve_fn=solve_fn)

    def translate_step(state: State) -> State:
        text = (state.get("text") or "").strip()
        if not text:
            return {"parse_report": [], "history": _log(state, "No messages to translate")}
        problem = Problem.model_validate(state["problem"])
        lines = translate(text, problem, state.get("sender"))
        updated = apply_rules(problem, lines)
        ok = sum(1 for ln in lines if ln.ok)
        return {
            "problem": problem_to_dict(updated),
            "parse_report": explain(lines, problem),
            "history": _log(state, f"Understood {ok} of {len(lines)} messages"),
        }

    def solve_step(state: State) -> State:
        problem = Problem.model_validate(state["problem"])
        rounds = state.get("rounds", 0)
        r = solve_fn(problem)
        if r.verified:
            outcome = "SOLVED"
        elif r.status == "INFEASIBLE" and rounds < MAX_ROUNDS:
            outcome = "NEEDS_DECISION"
        else:
            outcome = "UNRESOLVED"
        return {
            "result": result_to_dict(r),
            "outcome": outcome,
            "history": _log(state, f"Solve {rounds + 1}: {r.badge()}"),
        }

    def advise_step(state: State) -> State:
        problem = Problem.model_validate(state["problem"])
        view = SimpleNamespace(**state["result"])
        conflict = summarize_conflict(problem, view)
        options = suggest_fn(problem, view)
        update: State = {"conflict": conflict}
        if not options:
            update["options"] = []
            update["outcome"] = "NO_OPTIONS"
            update["history"] = _log(state, "No single change resolves the conflict")
            return update
        update["options"] = [
            {
                "label": o.label,
                "kind": o.kind,
                "summary": o.summary,
                "cost": o.result.cost,
                "objective": o.result.objective,
                "problem": problem_to_dict(o.problem),
            }
            for o in options
        ]
        update["history"] = _log(state, f"Offered {len(options)} verified options")
        return update

    def choose_step(state: State) -> State:
        # Nothing with side effects may happen before ask_fn: a LangGraph interrupt re-runs this
        # step from the top when the manager's answer arrives.
        payload = {
            "conflict": state["conflict"],
            "options": [
                {k: o[k] for k in ("label", "kind", "summary", "cost")} for o in state["options"]
            ],
        }
        answer = str(ask_fn(payload)).strip().upper()
        if answer not in {o["label"] for o in state["options"]}:
            return {
                "chosen": CANCEL,
                "outcome": "CANCELLED",
                "history": _log(state, "Manager declined all options"),
            }
        return {"chosen": answer}

    def apply_step(state: State) -> State:
        option = next(o for o in state["options"] if o["label"] == state["chosen"])
        return {
            "problem": option["problem"],
            "options": [],
            "rounds": state.get("rounds", 0) + 1,
            "history": _log(state, f"Chose {option['label']}: {option['summary']}"),
        }

    def after_solve(state: State) -> str:
        return "advise" if state["outcome"] == "NEEDS_DECISION" else "end"

    def after_advise(state: State) -> str:
        return "end" if state["outcome"] == "NO_OPTIONS" else "choose"

    def after_choose(state: State) -> str:
        return "end" if state["outcome"] == "CANCELLED" else "apply"

    return Flow(
        translate_step,
        solve_step,
        advise_step,
        choose_step,
        apply_step,
        after_solve,
        after_advise,
        after_choose,
    )


def initial_state(problem: Problem, text: str = "", sender: str | None = None) -> State:
    return {
        "problem": problem_to_dict(problem),
        "text": text,
        "sender": sender,
        "rounds": 0,
        "history": [],
    }


def run_reference(flow: Flow, state: State) -> State:
    """Run the workflow in a plain loop (same steps and routing as the LangGraph version)."""
    state = dict(state)
    state.update(flow.translate(state))
    while True:
        state.update(flow.solve(state))
        if flow.after_solve(state) == "end":
            return state
        state.update(flow.advise(state))
        if flow.after_advise(state) == "end":
            return state
        state.update(flow.choose(state))
        if flow.after_choose(state) == "end":
            return state
        state.update(flow.apply(state))
