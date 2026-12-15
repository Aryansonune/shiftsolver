"""Forecast next week, build a roster, show the verification badge.

Run: python scripts/demo_solve.py             -> a verified roster
     python scripts/demo_solve.py --break     -> the impossible-rules demo (INFEASIBLE + conflict)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from shiftsolver.advisor import suggest_options, summarize_conflict
from shiftsolver.config import Settings
from shiftsolver.forecast import forecast_next_week, load_hourly, required_headcount
from shiftsolver.schema import (
    MaxHours,
    MinRest,
    PreferOff,
    Problem,
    RequireStaff,
    Staff,
    Unavailable,
    demand_from_headcount,
)
from shiftsolver.solver import solve

NAMES = [
    "Ananya",
    "Rohan",
    "Priya",
    "Arjun",
    "Meera",
    "Kabir",
    "Isha",
    "Vikram",
    "Neha",
    "Aditya",
    "Sneha",
    "Rahul",
    "Pooja",
    "Karan",
    "Divya",
    "Siddharth",
    "Riya",
    "Manish",
    "Tanvi",
    "Yash",
    "Kavya",
    "Harsh",
    "Nisha",
    "Varun",
    "Aarti",
    "Dev",
    "Simran",
    "Nikhil",
    "Shreya",
    "Aman",
]


def main() -> int:
    cfg = Settings.from_env()
    if not Path(cfg.data_path).exists():
        print(f"{cfg.data_path} not found. Run: python scripts/download_data.py")
        return 1
    series = load_hourly(cfg.data_path)
    headcount = required_headcount(
        forecast_next_week(series),
        cfg.shifts,
        cfg.customers_per_staff_hour,
        cfg.min_staff_per_shift,
    )
    demand, start = demand_from_headcount(headcount)

    shifts_needed = int(headcount["required"].sum())
    n_staff = min(len(NAMES), math.ceil(shifts_needed / 4) + 2)  # ~4 shifts each, plus slack
    staff = [Staff(id=NAMES[i], hourly_rate=120 + 10 * (i % 5)) for i in range(n_staff)]

    constraints = [
        MaxHours(hours=40),
        MinRest(hours=11),
        Unavailable(staff=NAMES[0], day=2, shift="evening"),
        PreferOff(staff=NAMES[1], day=4, weight=8),
    ]
    if "--break" in sys.argv:
        worst = max(demand, key=lambda d: d.required)
        constraints += [
            Unavailable(staff=s.id, day=worst.day, shift=worst.shift) for s in staff[:-2]
        ]
        constraints.append(RequireStaff(day=worst.day, shift=worst.shift, count=worst.required))

    problem = Problem(
        staff=staff, shifts=cfg.shifts, demand=demand, constraints=constraints, start_date=start
    )
    print(f"{len(staff)} staff, {shifts_needed} shifts needed this week")
    result = solve(problem)
    print(result.badge(), f"({result.solve_seconds:.2f}s)")

    if result.status == "INFEASIBLE":
        print("\nThese rules cannot all be true at once:")
        for line in summarize_conflict(problem, result):
            print(f"  - {line}")
        print("\nOptions (each one re-solved and verified):")
        options = suggest_options(problem, result)
        for option in options:
            print(f"  {option.label}) {option.summary}")
            print(f"     -> {option.result.badge()}")
        if not options:
            print("  none found: no single change to these rules fixes the conflict")
        return 0

    by_slot: dict[tuple[int, str], list[str]] = {}
    for s, d, sh in result.assignments:
        by_slot.setdefault((d, sh), []).append(s)
    for d in range(7):
        for sh in problem.shifts:
            names = ", ".join(sorted(by_slot.get((d, sh), [])))
            print(f"{problem.day_label(d):>10} {sh:<8} {names}")
    if result.unmet_preferences:
        print("Preferences not granted:", ", ".join(result.unmet_preferences))
    return 0


if __name__ == "__main__":
    sys.exit(main())
