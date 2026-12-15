"""Tradeoff advisor: turns an INFEASIBLE conflict into a few concrete, verified options.

The solver tells us WHICH rules clash (`conflict_core`). This module tries the mildest change to
each of those rules, re-solves, and only offers a change that produces a roster passing the
independent checker. Nothing here is a guess and no language model is involved.

Options are listed in this order: policy limits the manager owns (budget, hours, rest), then
people's time (asking someone to cover a shift they marked unavailable), then service level
(running a shift with fewer staff than the forecast asks for). Within a kind, the cheapest
verified roster wins.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shiftsolver.schema import Problem

if TYPE_CHECKING:
    from shiftsolver.solver import SolveResult

MAX_RULES_TRIED = 60  # safety limit on how many conflicting rules we try to relax
HOURS_STEP = 4  # how far each "raise the hour limit" attempt goes
HOURS_STEPS = 6
KIND_ORDER = {"budget_cap": 0, "max_hours": 1, "min_rest": 2, "unavailable": 3, "headcount": 4}


@dataclass
class Option:
    label: str  # "A", "B", "C"
    kind: str  # which kind of rule is being relaxed
    summary: str  # plain-English description of the change
    problem: Problem  # the changed problem (adopt it to apply the option)
    result: SolveResult  # the verified roster for the changed problem


# ------------------------------------------------------------------------- summaries
def _join(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def summarize_conflict(problem: Problem, result: SolveResult) -> list[str]:
    """Readable lines for the conflict. Unavailability is grouped per shift and counts everyone
    unavailable then (the solver may need only some of them to prove the clash)."""
    by_id = {c.id: c for c in problem.constraints}
    slots: list[tuple[int, str | None]] = []
    coverage = 0
    lines = []
    for rid in result.conflict_core:
        c = by_id.get(rid)
        if c is not None and c.kind == "unavailable":
            if (c.day, c.shift) not in slots:
                slots.append((c.day, c.shift))
        elif rid.startswith("coverage:"):
            coverage += 1
            if coverage <= 3:
                lines.append(result.descriptions[rid])
        else:
            lines.append(result.descriptions[rid])
    if coverage > 3:
        lines.append(f"... and {coverage - 3} more forecast coverage requirements")
    for day, shift in slots:
        names = sorted(
            c.staff
            for c in problem.constraints
            if c.kind == "unavailable" and (c.day, c.shift) == (day, shift)
        )
        when = f"{problem.day_label(day)} {shift or 'all day'}"
        count = f"{len(names)} of {len(problem.staff)}"
        lines.append(f"{count} staff unavailable {when}: {_join(names)}")
    return lines


# ----------------------------------------------------------------------- problem edits
def _edit(problem: Problem, rule_id: str, replacement=None) -> Problem:
    """Copy of `problem` with one constraint replaced, or removed when replacement is None."""
    edited = problem.model_copy(deep=True)
    kept = []
    for c in edited.constraints:
        if c.id != rule_id:
            kept.append(c)
        elif replacement is not None:
            kept.append(replacement)
    edited.constraints = kept
    return edited


def _slot_need(problem: Problem, day: int, shift: str) -> int:
    """Headcount actually demanded for a shift: the forecast or a manager's requirement."""
    need = next((dm.required for dm in problem.demand if dm.day == day and dm.shift == shift), 0)
    for c in problem.constraints:
        if c.kind == "require_staff" and c.day == day and c.shift == shift:
            need = max(need, c.count)
    return need


def _with_headcount(problem: Problem, day: int, shift: str, k: int) -> Problem:
    """Copy of `problem` where the shift needs at most `k` staff (forecast and requirements)."""
    edited = problem.model_copy(deep=True)
    for dm in edited.demand:
        if dm.day == day and dm.shift == shift:
            dm.required = min(dm.required, k)
    kept = []
    for c in edited.constraints:
        if c.kind == "require_staff" and c.day == day and c.shift == shift:
            if k == 0:
                continue
            c.count = min(c.count, k)
        kept.append(c)
    edited.constraints = kept
    return edited


# ---------------------------------------------------------- mildest-first relaxations
Move = tuple[str, Problem]


def _headcount_moves(problem: Problem, day: int, shift: str) -> Iterator[Move]:
    need = _slot_need(problem, day, shift)
    label = f"{problem.day_label(day)} {shift}"
    for k in range(need - 1, -1, -1):
        text = f"Run {label} with {k} staff instead of {need}"
        yield text, _with_headcount(problem, day, shift, k)


def _hours_moves(problem: Problem, c) -> Iterator[Move]:
    who = c.staff or "everyone"
    for step in range(1, HOURS_STEPS + 1):
        hours = c.hours + HOURS_STEP * step
        text = f"Raise the weekly hour limit for {who} from {c.hours}h to {hours}h"
        yield text, _edit(problem, c.id, c.model_copy(update={"hours": hours}))


def _rest_moves(problem: Problem, c) -> Iterator[Move]:
    gaps = {problem.rest_gap(a, b) for a in problem.shifts for b in problem.shifts}
    for gap in sorted((g for g in gaps if g < c.hours), reverse=True):
        text = f"Reduce the minimum rest between days from {c.hours}h to {gap}h"
        yield text, _edit(problem, c.id, c.model_copy(update={"hours": gap}))


def _budget_moves(problem: Problem, c, solve_fn, time_limit_s: float) -> Iterator[Move]:
    """Raise the cap to the payroll of the best roster that exists without it."""
    r = solve_fn(_edit(problem, c.id), time_limit_s=time_limit_s, find_core=False)
    if r.verified:
        text = f"Raise the weekly payroll cap from Rs {c.amount:,} to Rs {r.cost:,}"
        yield text, _edit(problem, c.id, c.model_copy(update={"amount": r.cost}))


def _waiver_moves(problem: Problem, rules: list) -> Iterator[Move]:
    """Ask the cheapest staff to cover a shift they marked unavailable, as few as needed.

    Every unavailability rule for that shift is a candidate, not only the ones the conflict
    finder happened to keep.
    """
    slots = sorted({(c.day, c.shift) for c in rules}, key=lambda s: (s[0], s[1] or ""))
    for day, shift in slots:
        group = [
            c
            for c in problem.constraints
            if c.kind == "unavailable" and (c.day, c.shift) == (day, shift)
        ]
        group.sort(key=lambda c: (problem.rate(c.staff), c.staff))
        edited = problem
        names: list[str] = []
        for c in group:
            edited = _edit(edited, c.id)
            names.append(c.staff)
            when = f"{problem.day_label(day)} {shift or 'all day'}"
            yield f"Ask {_join(names)} to work {when} despite being unavailable", edited


# ------------------------------------------------------------------------- the advisor
def suggest_options(
    problem: Problem,
    result: SolveResult,
    max_options: int = 3,
    time_limit_s: float = 3.0,
    solve_fn: Callable[..., SolveResult] | None = None,
) -> list[Option]:
    """Return up to `max_options` verified ways to resolve an INFEASIBLE `result`.

    The mildest working change is found for each conflicting rule (a shift's forecast and any
    manager requirement for it count as one headcount). The best option of each kind is kept so
    the options are genuinely different, then listed in KIND_ORDER.
    """
    if solve_fn is None:
        from shiftsolver.solver import solve as solve_fn

    def attempt(kind: str, moves: Iterator[Move]) -> Option | None:
        for text, changed in moves:
            r = solve_fn(changed, time_limit_s=time_limit_s, find_core=False)
            if r.verified:
                return Option("", kind, text, changed, r)
        return None

    by_id = {c.id: c for c in problem.constraints}
    found: list[Option | None] = []
    away: list = []
    slots: set[tuple[int, str]] = set()

    for rid in sorted(result.conflict_core)[:MAX_RULES_TRIED]:
        c = by_id.get(rid)
        if rid.startswith("coverage:"):
            _, day_text, shift = rid.split(":", 2)
            slots.add((int(day_text), shift))
        elif c is None:
            continue
        elif c.kind == "require_staff":
            slots.add((c.day, c.shift))
        elif c.kind == "max_hours":
            found.append(attempt("max_hours", _hours_moves(problem, c)))
        elif c.kind == "min_rest":
            found.append(attempt("min_rest", _rest_moves(problem, c)))
        elif c.kind == "budget_cap":
            found.append(attempt("budget_cap", _budget_moves(problem, c, solve_fn, time_limit_s)))
        elif c.kind == "unavailable":
            away.append(c)

    for day, shift in sorted(slots):
        found.append(attempt("headcount", _headcount_moves(problem, day, shift)))
    found.append(attempt("unavailable", _waiver_moves(problem, away)))

    best: dict[str, Option] = {}
    for option in filter(None, found):
        current = best.get(option.kind)
        if current is None or option.result.objective < current.result.objective:
            best[option.kind] = option
    ranked = sorted(best.values(), key=lambda o: (KIND_ORDER[o.kind], o.result.objective))
    ranked = ranked[:max_options]
    for label, option in zip("ABCDEFGH", ranked, strict=False):
        option.label = label
    return ranked
