"""Independent roster checker, written in plain Python with no solver involved.

The CP-SAT model is *asked* to respect every hard rule; this module *checks* that it did. The
"0 Rule Violations" badge comes from here, so a bug in the solver encoding cannot hide itself.
"""

from __future__ import annotations

from collections import Counter

from shiftsolver.schema import Problem

# A roster is a set of (staff_id, day, shift) assignments.
Assignment = tuple[str, int, str]


def roster_cost(problem: Problem, roster: set[Assignment]) -> int:
    return sum(problem.rate(s) * problem.shift_hours(sh) for s, _, sh in roster)


def verify(problem: Problem, roster: set[Assignment]) -> list[str]:
    """Return a list of human-readable hard-rule violations (empty list = fully valid)."""
    out: list[str] = []
    staff_ids = set(problem.staff_ids)

    for s, d, sh in roster:
        if s not in staff_ids or sh not in problem.shifts or not 0 <= d <= 6:
            out.append(f"unknown assignment {(s, d, sh)}")

    per_day = Counter((s, d) for s, d, _ in roster)
    for (s, d), n in per_day.items():
        if n > 1:
            out.append(f"{s} works {n} shifts on {problem.day_label(d)}")

    headcount = Counter((d, sh) for _, d, sh in roster)
    for dm in problem.demand:
        have = headcount[(dm.day, dm.shift)]
        if have < dm.required:
            out.append(
                f"[coverage:{dm.day}:{dm.shift}] {problem.day_label(dm.day)} {dm.shift}: "
                f"{have} staff, forecast needs {dm.required}"
            )

    for c in problem.constraints:
        kind = c.kind
        if kind == "unavailable":
            for s, d, sh in roster:
                if s == c.staff and d == c.day and (c.shift is None or sh == c.shift):
                    out.append(f"[{c.id}] {problem.describe(c)} but is rostered on {sh}")
        elif kind == "max_hours":
            targets = [c.staff] if c.staff else problem.staff_ids
            for s in targets:
                hours = sum(problem.shift_hours(sh) for st, _, sh in roster if st == s)
                if hours > c.hours:
                    out.append(f"[{c.id}] {s} works {hours}h, limit {c.hours}h")
        elif kind == "min_rest":
            by_staff: dict[str, set[tuple[int, str]]] = {}
            for s, d, sh in roster:
                by_staff.setdefault(s, set()).add((d, sh))
            for s, days in by_staff.items():
                for d, a in days:
                    for d2, b in days:
                        if d2 == d + 1 and problem.rest_gap(a, b) < c.hours:
                            out.append(
                                f"[{c.id}] {s}: only {problem.rest_gap(a, b)}h rest between "
                                f"{problem.day_label(d)} {a} and {problem.day_label(d2)} {b}"
                            )
        elif kind == "require_staff":
            have = headcount[(c.day, c.shift)]
            if have < c.count:
                out.append(f"[{c.id}] {problem.describe(c)} but only {have} rostered")
        elif kind == "budget_cap":
            cost = roster_cost(problem, roster)
            if cost > c.amount:
                out.append(f"[{c.id}] payroll Rs {cost:,} exceeds cap Rs {c.amount:,}")
    return out


def unmet_preferences(problem: Problem, roster: set[Assignment]) -> list[str]:
    """Soft goals that the roster did not grant (not violations, just reported)."""
    missed = []
    for c in problem.constraints:
        if c.kind != "prefer_off":
            continue
        if any(
            s == c.staff and d == c.day and (c.shift is None or sh == c.shift)
            for s, d, sh in roster
        ):
            missed.append(c.id)
    return missed
