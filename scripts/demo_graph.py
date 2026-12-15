"""The whole workflow in the terminal: messages -> solve -> conflict -> you choose -> re-solve.

Run: python scripts/demo_graph.py                 (built-in impossible request, asks you to choose)
     python scripts/demo_graph.py --choose A      (answer automatically)
     python scripts/demo_graph.py "Ananya cannot work Friday evening"
"""

from __future__ import annotations

import sys
from pathlib import Path

from shiftsolver.config import Settings
from shiftsolver.graph import Scheduler
from shiftsolver.sample import build_sample_problem, busiest_slot


def main() -> int:
    args = sys.argv[1:]
    choice = None
    if "--choose" in args:
        i = args.index("--choose")
        choice = args[i + 1]
        del args[i : i + 2]

    if not Path(Settings.from_env().data_path).exists():
        print("data/raw/hour.csv not found. Run: python scripts/download_data.py")
        return 1
    problem = build_sample_problem()

    text = " ".join(args)
    if not text:
        day, shift, need = busiest_slot(problem)
        when = f"{problem.day_label(day).split()[0]} {shift}"
        n = len(problem.staff)
        text = (
            f"Give {n - 3} out of {n} staff members {when} off, and require {need} staff on {when}."
        )
    print(f"Messages: {text}\n")

    scheduler = Scheduler()
    state = scheduler.start(problem, text)
    print("\n".join(state.get("parse_report", [])))
    print(f"\n{state['result']['badge']}")

    while (question := scheduler.pending()) is not None:
        print("\nThese rules cannot all be true at once:")
        print("\n".join(f"  - {line}" for line in question["conflict"]))
        print("\nOptions (each one re-solved and verified):")
        for o in question["options"]:
            print(f"  {o['label']}) {o['summary']}   [payroll Rs {o['cost']:,}]")
        answer = choice or input("\nChoose an option letter (or press Enter to cancel): ")
        state = scheduler.choose(answer.strip() or "cancel")
        print(f"\n{state['result']['badge']}")

    print(f"\nOutcome: {state['outcome']}")
    print("History:\n" + "\n".join(f"  {i}. {h}" for i, h in enumerate(state["history"], 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
