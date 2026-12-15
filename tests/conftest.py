"""Shared test helpers: a tiny fake solver so workflow tests run without OR-Tools."""

from dataclasses import dataclass, field

import pytest


@dataclass
class FakeResult:
    status: str
    cost: int | None = None
    objective: float | None = None
    assignments: list = field(default_factory=list)
    conflict_core: list = field(default_factory=list)
    descriptions: dict = field(default_factory=dict)
    violations: list = field(default_factory=list)
    unmet_preferences: list = field(default_factory=list)
    solve_seconds: float = 0.0

    @property
    def verified(self) -> bool:
        return self.status == "OPTIMAL" and not self.violations

    def badge(self) -> str:
        if self.verified:
            return f"STATUS: OPTIMAL | 0 Rule Violations | Cost: Rs {self.cost:,}"
        return f"STATUS: {self.status} | {len(self.conflict_core)} conflicting rules"


def fake_solve(problem, time_limit_s=0.0, find_core=True):
    """Solvable iff every (day, shift) has at least as many available staff as it needs."""
    need = {(dm.day, dm.shift): dm.required for dm in problem.demand}
    for c in problem.constraints:
        if c.kind == "require_staff":
            need[(c.day, c.shift)] = max(need.get((c.day, c.shift), 0), c.count)
    for (day, shift), n in need.items():
        away = [
            c
            for c in problem.constraints
            if c.kind == "unavailable" and c.day == day and c.shift in (None, shift)
        ]
        if len(problem.staff_ids) - len({c.staff for c in away}) < n:
            if not find_core:
                return FakeResult("INFEASIBLE")
            core = [
                c
                for c in problem.constraints
                if c in away or (c.kind == "require_staff" and (c.day, c.shift) == (day, shift))
            ]
            return FakeResult(
                "INFEASIBLE",
                conflict_core=[c.id for c in core],
                descriptions={c.id: problem.describe(c) for c in core},
            )
    total = sum(need.values())
    return FakeResult("OPTIMAL", cost=100 * total, objective=float(total))


@pytest.fixture
def solver():
    return fake_solve
