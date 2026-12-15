"""LangGraph wiring for the scheduling workflow, plus a small `Scheduler` wrapper for apps.

The steps live in flow.py. Here they become graph nodes, the routers become conditional edges, and
the manager's decision is a real `interrupt()`: the graph pauses with its state saved by the
checkpointer and continues when `Scheduler.choose()` resumes it.
"""

from __future__ import annotations

import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from shiftsolver.flow import make_flow
from shiftsolver.schema import Problem


class GraphState(TypedDict, total=False):
    problem: dict  # the Problem as plain data
    text: str  # pasted staff messages
    sender: str | None
    parse_report: list[str]
    result: dict
    conflict: list[str]
    options: list[dict]
    chosen: str
    rounds: int
    outcome: str  # SOLVED | NEEDS_DECISION | NO_OPTIONS | CANCELLED | UNRESOLVED
    history: list[str]


def build_graph(solve_fn=None, suggest_fn=None, checkpointer=None):
    """Compile the workflow. A checkpointer is required for interrupts (memory by default)."""
    if solve_fn is None:
        from shiftsolver.solver import solve as solve_fn

    flow = make_flow(solve_fn, ask_fn=interrupt, suggest_fn=suggest_fn)

    graph = StateGraph(GraphState)
    graph.add_node("translate", flow.translate)
    graph.add_node("solve", flow.solve)
    graph.add_node("advise", flow.advise)
    graph.add_node("choose", flow.choose)
    graph.add_node("apply", flow.apply)

    graph.add_edge(START, "translate")
    graph.add_edge("translate", "solve")
    graph.add_conditional_edges("solve", flow.after_solve, {"advise": "advise", "end": END})
    graph.add_conditional_edges("advise", flow.after_advise, {"choose": "choose", "end": END})
    graph.add_conditional_edges("choose", flow.after_choose, {"apply": "apply", "end": END})
    graph.add_edge("apply", "solve")
    return graph.compile(checkpointer=checkpointer or MemorySaver())


class Scheduler:
    """One scheduling session: start it, see whether it is waiting for a decision, answer it."""

    def __init__(self, solve_fn=None, suggest_fn=None):
        self.app = build_graph(solve_fn, suggest_fn)
        self.config: dict[str, Any] = {
            "configurable": {"thread_id": uuid.uuid4().hex},
            "recursion_limit": 60,
        }

    def start(self, problem: Problem, text: str = "", sender: str | None = None) -> dict:
        state = {
            "problem": problem.model_dump(mode="json"),
            "text": text,
            "sender": sender,
            "rounds": 0,
            "history": [],
        }
        self.app.invoke(state, self.config)
        return self.values

    @property
    def values(self) -> dict:
        return dict(self.app.get_state(self.config).values)

    def pending(self) -> dict | None:
        """The question the graph is paused on (conflict + options), or None if it has finished."""
        for task in self.app.get_state(self.config).tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None

    def choose(self, label: str) -> dict:
        """Answer the pending question with an option label ('A', 'B', ...) or 'cancel'."""
        self.app.invoke(Command(resume=label), self.config)
        return self.values
