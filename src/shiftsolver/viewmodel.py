"""Turns a Problem and a roster into tables and a badge for display (no Streamlit import).

Keeping this separate from the page means the display logic is plain pandas and is unit tested.
"""

from __future__ import annotations

from collections import Counter
from html import escape

import pandas as pd

from shiftsolver.schema import Problem

GREEN = ("#0f5132", "#d1e7dd", "#badbcc")
RED = ("#842029", "#f8d7da", "#f5c2c7")
AMBER = ("#664d03", "#fff3cd", "#ffecb5")
SHIFT_COLOURS = ["#cfe2ff", "#ffe5d0", "#e2d9f3", "#d1f0e6"]


def shift_codes(problem: Problem) -> dict[str, str]:
    """Short cell labels: first three letters of each shift, or the full name if those clash."""
    short = {name: name[:3] for name in problem.shifts}
    return short if len(set(short.values())) == len(short) else {n: n for n in problem.shifts}


def _slots(problem: Problem) -> list[tuple[int, str]]:
    return [(d, sh) for d in range(7) for sh in problem.shifts]


def roster_by_person(problem: Problem, assignments) -> pd.DataFrame:
    """One row per person, one column per day and shift, plus shift, hour and pay totals."""
    codes = shift_codes(problem)
    slots = _slots(problem)
    labels = [f"{problem.day_label(d)} {codes[sh]}" for d, sh in slots]
    worked: dict[str, dict[tuple[int, str], str]] = {s: {} for s in problem.staff_ids}
    for s, d, sh in assignments:
        worked[s][(d, sh)] = codes[sh]
    rows = []
    for s in problem.staff_ids:
        row = {label: worked[s].get(slot, "") for label, slot in zip(labels, slots, strict=True)}
        hours = sum(problem.shift_hours(sh) for _, sh in worked[s])
        row["Shifts"] = len(worked[s])
        row["Hours"] = hours
        row["Pay (Rs)"] = hours * problem.rate(s)
        rows.append(row)
    return pd.DataFrame(rows, index=problem.staff_ids)


def roster_by_slot(problem: Problem, assignments) -> pd.DataFrame:
    """Calendar view: one row per shift, one column per day, cells list who is working."""
    names: dict[tuple[int, str], list[str]] = {slot: [] for slot in _slots(problem)}
    for s, d, sh in assignments:
        names[(d, sh)].append(s)
    table = {
        problem.day_label(d): [", ".join(sorted(names[(d, sh)])) for sh in problem.shifts]
        for d in range(7)
    }
    return pd.DataFrame(table, index=list(problem.shifts))


def slot_need(problem: Problem, day: int, shift: str) -> int:
    need = next((dm.required for dm in problem.demand if dm.day == day and dm.shift == shift), 0)
    for c in problem.constraints:
        if c.kind == "require_staff" and c.day == day and c.shift == shift:
            need = max(need, c.count)
    return need


def required_table(problem: Problem) -> pd.DataFrame:
    """The headcount each shift needs (forecast, or a manager's higher requirement)."""
    table = {
        problem.day_label(d): [slot_need(problem, d, sh) for sh in problem.shifts] for d in range(7)
    }
    return pd.DataFrame(table, index=list(problem.shifts))


def coverage_table(problem: Problem, assignments) -> pd.DataFrame:
    """Needed vs rostered for every shift, with a status column."""
    have = Counter((d, sh) for _, d, sh in assignments)
    rows = []
    for d, sh in _slots(problem):
        need = slot_need(problem, d, sh)
        rows.append(
            {
                "Day": problem.day_label(d),
                "Shift": sh,
                "Needed": need,
                "Rostered": have[(d, sh)],
                "Status": "OK" if have[(d, sh)] >= need else "SHORT",
            }
        )
    return pd.DataFrame(rows)


def cell_colours(problem: Problem) -> dict[str, str]:
    """Background colour for each shift code in the by-person grid."""
    codes = shift_codes(problem)
    return {codes[sh]: SHIFT_COLOURS[i % len(SHIFT_COLOURS)] for i, sh in enumerate(problem.shifts)}


def badge_html(result: dict) -> str:
    """The verification badge: green when verified, red when the rules clash, amber otherwise."""
    if result.get("verified"):
        fg, bg, border = GREEN
    elif result.get("status") == "INFEASIBLE":
        fg, bg, border = RED
    else:
        fg, bg, border = AMBER
    style = (
        f"display:inline-block;padding:8px 14px;border-radius:8px;font-weight:600;"
        f"font-family:monospace;color:{fg};background:{bg};border:1px solid {border}"
    )
    return f'<div style="{style}">{escape(result["badge"])}</div>'
