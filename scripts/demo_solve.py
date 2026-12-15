"""Forecast next week, build a roster, show the verification badge.

Run: python scripts/demo_solve.py             -> a verified roster
     python scripts/demo_solve.py --break     -> the impossible-rules demo (INFEASIBLE + conflict)
"""

from __future__ import annotations

import sys
from pathlib import Path

from shiftsolver.advisor import suggest_options, summarize_conflict
from shiftsolver.config import Settings
from shiftsolver.sample import build_sample_problem, busiest_slot
from shiftsolver.schema import PreferOff, RequireStaff, Unavailable
from shiftsolver.solver import solve


def main() -> int:
    cfg = Settings.from_env()
    if not Path(cfg.data_path).exists():
        print(f"{cfg.data_path} not found. Run: python scripts/download_data.py")
        return 1
    base = build_sample_problem(cfg)
    staff = base.staff
    extra = [
        Unavailable(staff=staff[0].id, day=2, shift="evening"),
        PreferOff(staff=staff[1].id, day=4, weight=8),
    ]
    if "--break" in sys.argv:
        day, shift, need = busiest_slot(base)
        extra += [Unavailable(staff=s.id, day=day, shift=shift) for s in staff[:-2]]
        extra.append(RequireStaff(day=day, shift=shift, count=need))

    problem = build_sample_problem(cfg, extra_constraints=extra)
    shifts_needed = sum(d.required for d in problem.demand)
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
