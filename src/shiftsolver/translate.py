"""Plain-English messages -> typed constraints, with no API key and no language model.

Every message ends in exactly one of two states: it becomes validated constraint objects, or it is
returned with a reason it could not be understood. Nothing is silently dropped or guessed, and the
caller (the app) is expected to show the parsed result to the manager for confirmation.

Anything that can produce `ParsedLine` objects can replace `RuleBasedTranslator` (for example an
LLM-backed translator later): the solver only ever sees validated constraint objects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import ValidationError

from shiftsolver.schema import (
    BudgetCap,
    MaxHours,
    MinRest,
    PreferOff,
    Problem,
    RequireStaff,
    Unavailable,
)

# fmt: off
WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
# fmt: on
UNKNOWN_SHIFT_WORDS = ("night", "overnight", "afternoon", "midday", "noon", "early", "late")

_DAY_RE = re.compile(r"\b(" + "|".join(sorted(WEEKDAYS, key=len, reverse=True)) + r")\b")
_HOURS_RE = re.compile(r"(\d+)\s*(?:hours?|hrs?|h)\b")
_EVERYONE_RE = re.compile(
    r"\b(everyone|everybody|all staff|all employees|all workers|all of us|the whole team|"
    r"the entire team|each person|each staff member)\b"
)
_BUDGET_RE = re.compile(r"\b(payroll|budget|wages?|salary|salaries|labou?r cost|spend)\b")
_BACK_TO_BACK_RE = re.compile(
    r"back[ -]to[ -]back|clopen|night to morning|evening to morning|late to early|"
    r"evening then morning|evening followed by morning|close and open|closing and opening"
)
_PREFER_RE = re.compile(
    r"\b(prefer|prefers|rather|would (?:really |truly )?(?:like|love)|wants?|hopes?|"
    r"if possible|ideally)\b"
)
_STRONG_RE = re.compile(r"\b(really|strongly|badly|desperately)\b")
_MAX_CUE_RE = re.compile(
    r"\b(max|maximum|at most|no more than|not more than|more than|cap|capped|limit|up to|"
    r"under|below|not exceed|within)\b"
)
_UNAVAILABLE_CUE_RE = re.compile(
    r"\b(cannot|can't|cant|can not|won't|will not|unable|unavailable|not available|not free|"
    r"isn't available|is off|are off|has off|have off|off|exam|exams|test|appointment|class|"
    r"classes|busy|leave|sick|vacation|holiday|wedding|interview|doctor|dentist|travelling|"
    r"traveling|trip)\b"
)
_REQUIRE_NUMBER_RE = re.compile(
    r"\b(?:need|needs|require|requires|required|must have|want)\s+(?:at least\s+)?(\d+)\b"
    r"(?!\s*(?:hours?|hrs?|h)\b)"
)
_GIVE_OFF_RE = re.compile(
    r"\bgive\s+(\d+)\s+(?:out of|of)\s+(\d+)\s+(?:staff|people|employees|workers)"
    r"(?:\s+members?)?\b"
)
_SPLIT_AND_RE = re.compile(
    r",?\s+and\s+(?=(?:require|need|keep|cap|limit|give|make|at least|max|no)\b)", re.IGNORECASE
)


@dataclass
class ParsedLine:
    source: str
    constraints: list = field(default_factory=list)
    error: str | None = None  # set when the message could not be turned into rules
    notes: list[str] = field(default_factory=list)  # assumptions the manager should confirm

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.constraints)


class Translator(Protocol):
    def translate(
        self, text: str, context: Problem, sender: str | None = None
    ) -> list[ParsedLine]: ...


# ----------------------------------------------------------------------------- helpers
def split_messages(text: str) -> list[str]:
    """Split pasted text into single-rule messages (lines, semicolons, sentences, 'and require')."""
    parts: list[str] = []
    for chunk in re.split(r"[\n;]+", text):
        for sentence in re.split(r"(?<=[A-Za-z0-9\)])\.\s+(?=[A-Z])", chunk):
            parts.extend(_SPLIT_AND_RE.split(sentence))
    return [p.strip(" .,") for p in parts if p.strip(" .,")]


def _day_index(ctx: Problem, weekday: int) -> int:
    if ctx.start_date is None:
        return weekday
    return (weekday - ctx.start_date.weekday()) % 7


def _find_days(s: str, ctx: Problem) -> list[int]:
    days: list[int] = []

    def add(weekday: int):
        d = _day_index(ctx, weekday)
        if d not in days:
            days.append(d)

    for m in _DAY_RE.finditer(s):
        add(WEEKDAYS[m.group(1)])
    if re.search(r"\bweekends?\b", s):
        add(5)
        add(6)
    if re.search(r"\bweekdays?\b", s):
        for wd in range(5):
            add(wd)
    return days


def _find_shifts(s: str, ctx: Problem) -> tuple[list[str], str | None]:
    """Return (shifts named, error). An empty list means the whole day."""
    named = [n for n in ctx.shifts if re.search(rf"\b{re.escape(n.lower())}\b", s)]
    if named:
        return named, None
    unknown = [w for w in UNKNOWN_SHIFT_WORDS if re.search(rf"\b{w}\b", s)]
    if unknown:
        defined = ", ".join(ctx.shifts)
        return [], f"shift '{unknown[0]}' is not defined (defined shifts: {defined})"
    return [], None


def _find_staff(s: str, ctx: Problem, sender: str | None) -> tuple[list[str], str | None]:
    found = [
        (m.start(), sid)
        for sid in ctx.staff_ids
        if (m := re.search(rf"\b{re.escape(sid.lower())}\b", s))
    ]
    names = [sid for _, sid in sorted(found)]
    if re.search(r"\b(i|i'm|i've|me|my)\b", s):
        if sender is None:
            return names, "says 'I' but the sender is unknown; say who wrote it"
        if sender not in names:
            names.insert(0, sender)
    return names, None


def _amount(s: str) -> int | None:
    pattern = r"(₹|rs\.?|inr|rupees?)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k\b|thousand|lakhs?|lacs?)?"
    for m in re.finditer(pattern, s):
        if re.match(r"\s*(hours?|hrs?|h\b|staff|people|%)", s[m.end() : m.end() + 12]):
            continue
        value = float(m.group(2).replace(",", ""))
        suffix = m.group(3) or ""
        value *= 100_000 if suffix.startswith(("lakh", "lac")) else 1000 if suffix else 1
        if m.group(1) or suffix or value >= 1000:
            return int(value)
    return None


# ------------------------------------------------------------------------ the parser
def _parse(raw: str, ctx: Problem, sender: str | None) -> ParsedLine:
    line = ParsedLine(source=raw)
    s = raw.lower().replace("’", "'")

    def fail(reason: str) -> ParsedLine:
        line.constraints, line.error = [], reason
        return line

    shifts, shift_error = _find_shifts(s, ctx)
    days = _find_days(s, ctx)
    hours = _HOURS_RE.search(s)

    # --- payroll cap
    if _BUDGET_RE.search(s):
        amount = _amount(s)
        if amount is None:
            return fail("a payroll/budget limit was mentioned but no amount was found")
        line.constraints.append(BudgetCap(amount=amount))
        return line

    # --- rest between days
    if _BACK_TO_BACK_RE.search(s) or (hours and re.search(r"\brest\b|between shifts", s)):
        if hours:
            line.constraints.append(MinRest(hours=int(hours.group(1))))
            return line
        late = max(ctx.shifts, key=lambda n: ctx.shifts[n][1])
        early = min(ctx.shifts, key=lambda n: ctx.shifts[n][0])
        gap = ctx.rest_gap(late, early)
        line.constraints.append(MinRest(hours=gap + 1))
        line.notes.append(
            f"read as: no {late} shift followed by the next day's {early} shift "
            f"(only {gap}h rest), so minimum rest set to {gap + 1}h"
        )
        return line

    # --- weekly hour cap
    if hours and _MAX_CUE_RE.search(s):
        names, name_error = _find_staff(s, ctx, sender)
        if name_error:
            return fail(name_error)
        if not names and not _EVERYONE_RE.search(s):
            if re.search(r"part[- ]?time", s):
                return fail("staff types such as part-timers are not defined; name the people")
            line.notes.append("no one was named, so the limit applies to everyone")
        targets = names or [None]
        line.constraints += [MaxHours(staff=n, hours=int(hours.group(1))) for n in targets]
        return line

    # --- "give N out of M staff <day> <shift> off" (no names given)
    give = _GIVE_OFF_RE.search(s)
    if give and days:
        if shift_error:
            return fail(shift_error)
        n, m_total = int(give.group(1)), int(give.group(2))
        if n > len(ctx.staff):
            return fail(f"asked for {n} staff off but the roster has only {len(ctx.staff)}")
        chosen = ctx.staff_ids[:n]
        if m_total != len(ctx.staff):
            line.notes.append(f"message says {m_total} staff but the roster has {len(ctx.staff)}")
        line.notes.append(
            f"no names were given, so the first {n} staff in the roster were picked "
            f"({', '.join(chosen)}); edit if you meant others"
        )
        for sid in chosen:
            for d in days:
                for sh in shifts or [None]:
                    line.constraints.append(Unavailable(staff=sid, day=d, shift=sh))
        return line

    # --- required headcount for one shift
    need = _REQUIRE_NUMBER_RE.search(s)
    if need and not _MAX_CUE_RE.search(s.replace("at least", "")):
        if shift_error:
            return fail(shift_error)
        if len(days) != 1 or len(shifts) != 1:
            return fail("name one day and one shift, e.g. 'need 3 staff on Saturday evening'")
        count = int(need.group(1))
        line.constraints.append(RequireStaff(day=days[0], shift=shifts[0], count=count))
        return line

    # --- soft preference or hard unavailability
    prefer = bool(_PREFER_RE.search(s)) and bool(re.search(r"\boff\b|not work", s))
    if not prefer and not _UNAVAILABLE_CUE_RE.search(s):
        return fail(
            "no rule recognised. Examples: 'Ananya cannot work Wednesday evening', "
            "'cap everyone at 40 hours', 'need 3 staff on Saturday evening', "
            "'keep payroll under Rs 45,000'"
        )
    if shift_error:
        return fail(shift_error)
    if not days:
        return fail("no day of the week found")
    names, name_error = _find_staff(s, ctx, sender)
    if name_error:
        return fail(name_error)
    if not names and _EVERYONE_RE.search(s):
        names = ctx.staff_ids
    if not names:
        known = ", ".join(ctx.staff_ids[:8]) + (" ..." if len(ctx.staff_ids) > 8 else "")
        return fail(f"no staff member recognised (known: {known})")

    weight = 8 if _STRONG_RE.search(s) else 5
    for sid in names:
        for d in days:
            for sh in shifts or [None]:
                if prefer:
                    line.constraints.append(PreferOff(staff=sid, day=d, shift=sh, weight=weight))
                else:
                    line.constraints.append(Unavailable(staff=sid, day=d, shift=sh))
    return line


def _safe_parse(raw: str, ctx: Problem, sender: str | None) -> ParsedLine:
    try:
        return _parse(raw, ctx, sender)
    except ValidationError as exc:  # e.g. "need 0 staff", "rest of 30 hours"
        return ParsedLine(source=raw, error=f"invalid value: {exc.errors()[0]['msg']}")


@dataclass
class RuleBasedTranslator:
    def translate(self, text: str, context: Problem, sender: str | None = None) -> list[ParsedLine]:
        return [_safe_parse(message, context, sender) for message in split_messages(text)]


def translate(text: str, context: Problem, sender: str | None = None) -> list[ParsedLine]:
    return RuleBasedTranslator().translate(text, context, sender)


# ------------------------------------------------------------------ using the results
def explain(lines: list[ParsedLine], context: Problem) -> list[str]:
    """Human-readable report for the manager to confirm before anything is solved."""
    out = []
    for ln in lines:
        if ln.ok:
            out.append(f'OK    "{ln.source}"')
            out += [f"        -> {context.describe(c)}" for c in ln.constraints]
            out += [f"        note: {n}" for n in ln.notes]
        else:
            out.append(f'SKIP  "{ln.source}"')
            out.append(f"        reason: {ln.error}")
    return out


def apply(problem: Problem, lines: list[ParsedLine]) -> Problem:
    """New Problem with every successfully parsed constraint added (validated again)."""
    new = [c for ln in lines if ln.ok for c in ln.constraints]
    return Problem(
        staff=problem.staff,
        shifts=problem.shifts,
        demand=problem.demand,
        constraints=[*problem.constraints, *new],
        start_date=problem.start_date,
    )
