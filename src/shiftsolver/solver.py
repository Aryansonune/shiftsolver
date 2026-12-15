"""CP-SAT roster model.

Decision variable x[s, d, sh] = 1 if staff s works shift sh on day d.

Two-step strategy (chosen after testing: guarding every rule with an on/off switch made proofs of
impossibility slow, because the solver can no longer add up capacity directly):

1. SOLVE with every rule applied directly. This is fast and gives OPTIMAL / FEASIBLE / INFEASIBLE.
2. If INFEASIBLE, find WHICH rules clash with a deletion filter: switch each rule off in turn and
   keep it off if the rest is still impossible. What remains is a minimal conflict: remove any one
   of those rules and a roster exists (unless a re-check timed out, in which case the set is
   still a valid conflict but may not be minimal).

Soft goals (granted time-off preferences, fair spread of shifts, low payroll) go in the objective.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from shiftsolver.schema import Problem
from shiftsolver.verify import Assignment, roster_cost, unmet_preferences, verify

W_PREFERENCE = 1000  # per unit of preference weight, per granted-away shift
W_FAIRNESS = 200  # per shift of difference between busiest and quietest person
CORE_BUDGET_S = 20.0  # total time allowed for conflict-finding
CORE_CHECK_LIMIT_S = 2.0  # time allowed for each re-check while shrinking the conflict


@dataclass
class SolveResult:
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN | MODEL_INVALID
    assignments: list[Assignment] = field(default_factory=list)
    cost: int | None = None
    objective: float | None = None
    conflict_core: list[str] = field(default_factory=list)  # rule ids behind INFEASIBLE
    descriptions: dict[str, str] = field(default_factory=dict)  # rule id -> plain English
    violations: list[str] = field(default_factory=list)  # from the independent checker
    unmet_preferences: list[str] = field(default_factory=list)
    solve_seconds: float = 0.0

    @property
    def solved(self) -> bool:
        return self.status in ("OPTIMAL", "FEASIBLE")

    @property
    def verified(self) -> bool:
        return self.solved and not self.violations

    def badge(self) -> str:
        if self.verified:
            return f"STATUS: {self.status} | 0 Rule Violations | Cost: Rs {self.cost:,}"
        if self.status == "INFEASIBLE":
            return f"STATUS: INFEASIBLE | {len(self.conflict_core)} conflicting rules"
        return f"STATUS: {self.status} | {len(self.violations)} violations"


def _build(problem: Problem, active: set[str] | None, with_objective: bool):
    """Build the model. `active` = rule ids to enforce (None = all). Returns (model, x, rules).

    `rules` maps every rule id (whether enforced or not) to its plain-English description.
    """
    model = cp_model.CpModel()
    staff, shifts, days = problem.staff_ids, list(problem.shifts), range(7)

    x = {
        (s, d, sh): model.new_bool_var(f"x_{s}_{d}_{sh}")
        for s in staff
        for d in days
        for sh in shifts
    }

    # Structural rule (never relaxable): nobody works two shifts in one day.
    for s in staff:
        for d in days:
            model.add_at_most_one(x[s, d, sh] for sh in shifts)

    rules: dict[str, str] = {}

    def enforced(rule_id: str, text: str) -> bool:
        rules[rule_id] = text
        return active is None or rule_id in active

    def total(s_list, d_list, sh_list):
        return sum(x[s, d, sh] for s in s_list for d in d_list for sh in sh_list)

    cost_expr = sum(
        problem.rate(s) * problem.shift_hours(sh) * x[s, d, sh]
        for s in staff
        for d in days
        for sh in shifts
    )
    penalties = []

    for dm in problem.demand:
        if dm.required == 0:
            continue
        rid = f"coverage:{dm.day}:{dm.shift}"
        if enforced(rid, problem.describe_coverage(dm)):
            model.add(total(staff, [dm.day], [dm.shift]) >= dm.required)

    for c in problem.constraints:
        if c.kind == "prefer_off":
            if with_objective:
                sh_list = [c.shift] if c.shift else shifts
                penalties.append(W_PREFERENCE * c.weight * total([c.staff], [c.day], sh_list))
            continue
        if not enforced(c.id, problem.describe(c)):
            continue
        if c.kind == "unavailable":
            model.add(total([c.staff], [c.day], [c.shift] if c.shift else shifts) == 0)
        elif c.kind == "max_hours":
            for s in [c.staff] if c.staff else staff:
                hours = sum(problem.shift_hours(sh) * x[s, d, sh] for d in days for sh in shifts)
                model.add(hours <= c.hours)
        elif c.kind == "min_rest":
            for s in staff:
                for d in range(6):
                    for a in shifts:
                        for b in shifts:
                            if problem.rest_gap(a, b) < c.hours:
                                model.add_bool_or([~x[s, d, a], ~x[s, d + 1, b]])
        elif c.kind == "require_staff":
            model.add(total(staff, [c.day], [c.shift]) >= c.count)
        elif c.kind == "budget_cap":
            model.add(cost_expr <= c.amount)

    if with_objective:
        # Fairness: keep the busiest and quietest person's shift counts close together.
        max_t = model.new_int_var(0, 7, "max_shifts")
        min_t = model.new_int_var(0, 7, "min_shifts")
        for s in staff:
            n = total([s], days, shifts)
            model.add(max_t >= n)
            model.add(min_t <= n)
        model.minimize(cost_expr + sum(penalties) + W_FAIRNESS * (max_t - min_t))
    return model, x, rules


def _run(model, time_limit_s: float):
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    return solver, solver.status_name(status)


def _conflict_core(problem: Problem, rule_ids: list[str]) -> list[str]:
    """Deletion filter: drop every rule that is not needed for the impossibility."""
    core = list(rule_ids)
    deadline = time.perf_counter() + CORE_BUDGET_S
    for rid in rule_ids:
        if time.perf_counter() > deadline:
            break
        trial = [r for r in core if r != rid]
        model, _, _ = _build(problem, set(trial), with_objective=False)
        _, name = _run(model, CORE_CHECK_LIMIT_S)
        if name == "INFEASIBLE":  # still impossible without it -> it was not part of the clash
            core = trial
    return core


def solve(problem: Problem, time_limit_s: float = 10.0, find_core: bool = True) -> SolveResult:
    started = time.perf_counter()
    model, x, rules = _build(problem, None, with_objective=True)
    solver, name = _run(model, time_limit_s)
    result = SolveResult(status=name, descriptions=rules)

    if name in ("OPTIMAL", "FEASIBLE"):
        roster = {key for key, var in x.items() if solver.value(var)}
        result.assignments = sorted(roster)
        result.cost = roster_cost(problem, roster)
        result.objective = solver.objective_value
        result.violations = verify(problem, roster)  # independent check, not the solver's word
        result.unmet_preferences = unmet_preferences(problem, roster)
    elif name == "INFEASIBLE" and find_core:
        result.conflict_core = _conflict_core(problem, list(rules))
    result.solve_seconds = time.perf_counter() - started
    return result
