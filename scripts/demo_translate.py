"""Try the plain-English translator. No data, no API key, no solver needed.

Run: python scripts/demo_translate.py                       (built-in sample messages)
     python scripts/demo_translate.py "Ananya cannot work Friday evening"
"""

from __future__ import annotations

import sys
from datetime import date

from shiftsolver.schema import Demand, Problem, Staff
from shiftsolver.translate import explain, translate

NAMES = ["Ananya", "Rohan", "Priya", "Arjun", "Meera"]
SAMPLE = """\
Ananya cannot work Wednesday evening
I have an exam Tuesday evening
Arjun would prefer Sunday off
Cap everyone at 40 hours
No evening to morning back-to-back shifts
Cap part-timers at 20 hours
Ananya cannot work Wednesday night; keep total payroll under Rs 45,000
Give 4 out of 5 staff members Saturday evening off, and require 3 staff on Saturday evening.
"""


def main() -> int:
    context = Problem(
        staff=[Staff(id=n) for n in NAMES],
        shifts={"morning": (6, 14), "evening": (14, 22)},
        demand=[Demand(day=0, shift="morning", required=1)],
        start_date=date(2013, 1, 1),  # a Tuesday: day 0 = Tue
    )
    text = " ".join(sys.argv[1:]) or SAMPLE
    print(f"Staff: {', '.join(NAMES)} | shifts: morning 06-14, evening 14-22 | sender: Rohan\n")
    print("\n".join(explain(translate(text, context, sender="Rohan"), context)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
