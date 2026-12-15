"""Translator tests. Pure Python, so they need neither OR-Tools nor an API key."""

from datetime import date

import pytest

from shiftsolver.schema import (
    BudgetCap,
    Demand,
    MaxHours,
    MinRest,
    PreferOff,
    Problem,
    RequireStaff,
    Staff,
    Unavailable,
)
from shiftsolver.translate import apply, explain, split_messages, translate

NAMES = ["Ananya", "Rohan", "Priya", "Arjun", "Meera"]
SHIFTS = {"morning": (6, 14), "evening": (14, 22)}


def context(start=None):
    return Problem(
        staff=[Staff(id=n) for n in NAMES],
        shifts=SHIFTS,
        demand=[Demand(day=0, shift="morning", required=1)],
        start_date=start,
    )


def one(text, sender=None, start=None):
    lines = translate(text, context(start), sender)
    assert len(lines) == 1, [ln.source for ln in lines]
    return lines[0]


def test_unavailable_with_day_and_shift():
    ln = one("Ananya cannot work Wednesday evening")
    assert ln.ok and ln.constraints == [Unavailable(staff="Ananya", day=2, shift="evening")]


def test_unavailable_whole_day_and_contractions():
    ln = one("Rohan can't work Friday")
    assert ln.constraints == [Unavailable(staff="Rohan", day=4, shift=None)]
    ln = one("Rohan not available Thu morning")
    assert ln.constraints == [Unavailable(staff="Rohan", day=3, shift="morning")]


def test_first_person_needs_a_sender():
    ln = one("I have an exam Tuesday evening", sender="Rohan")
    assert ln.constraints == [Unavailable(staff="Rohan", day=1, shift="evening")]
    ln = one("I have an exam Tuesday evening")
    assert not ln.ok and "sender" in ln.error


def test_several_names_and_weekend():
    ln = one("Ananya and Priya are unavailable on Saturday morning")
    assert {c.staff for c in ln.constraints} == {"Ananya", "Priya"}
    ln = one("Meera is off on the weekend")
    assert [(c.staff, c.day) for c in ln.constraints] == [("Meera", 5), ("Meera", 6)]


def test_preference_is_soft_and_strength_changes_weight():
    ln = one("Arjun would prefer Sunday off")
    assert ln.constraints == [PreferOff(staff="Arjun", day=6, shift=None, weight=5)]
    ln = one("Arjun would really like Sunday off")
    assert ln.constraints[0].weight == 8


def test_max_hours_variants():
    assert one("Cap everyone at 40 hours").constraints == [MaxHours(staff=None, hours=40)]
    assert one("Priya can work at most 20 hours per week").constraints == [
        MaxHours(staff="Priya", hours=20)
    ]
    ln = one("max 24 hours for Ananya and Rohan")
    assert [(c.staff, c.hours) for c in ln.constraints] == [("Ananya", 24), ("Rohan", 24)]
    # "cannot work more than N hours" is an hour cap, not unavailability
    assert one("Ananya cannot work more than 20 hours").constraints == [
        MaxHours(staff="Ananya", hours=20)
    ]


def test_part_timers_are_refused_with_a_reason():
    ln = one("Cap part-timers at 20 hours")
    assert not ln.ok and "part-timers" in ln.error


def test_payroll_amounts():
    assert one("keep total payroll under ₹45,000").constraints == [BudgetCap(amount=45000)]
    assert one("budget 45k").constraints == [BudgetCap(amount=45000)]
    assert one("payroll at most Rs 1.5 lakh").constraints == [BudgetCap(amount=150000)]
    assert not one("keep the payroll low").ok


def test_required_headcount():
    ln = one("Need 3 staff on Saturday evening")
    assert ln.constraints == [RequireStaff(day=5, shift="evening", count=3)]
    ln = one("require 4 people Friday morning")
    assert ln.constraints == [RequireStaff(day=4, shift="morning", count=4)]
    assert not one("need 3 staff on Saturday").ok  # shift missing


def test_rest_rules():
    assert one("at least 11 hours rest between shifts").constraints == [MinRest(hours=11)]
    ln = one("No evening to morning back-to-back shifts")
    assert ln.constraints == [MinRest(hours=9)]  # evening ends 22:00, morning starts 06:00 = 8h
    assert "only 8h rest" in ln.notes[0]


def test_the_live_demo_sentence():
    lines = translate(
        "Give 4 out of 5 staff members Saturday evening off, and require 3 staff on Saturday "
        "evening.",
        context(),
    )
    assert len(lines) == 2 and all(ln.ok for ln in lines)
    off = lines[0].constraints
    assert [c.staff for c in off] == NAMES[:4]
    assert all(c.day == 5 and c.shift == "evening" for c in off)
    assert "first 4 staff" in lines[0].notes[0]  # the assumption is surfaced, not hidden
    assert lines[1].constraints == [RequireStaff(day=5, shift="evening", count=3)]


def test_undefined_shift_is_reported_not_guessed():
    ln = one("Ananya cannot work Wednesday night")
    assert not ln.ok
    assert "'night' is not defined" in ln.error and "morning, evening" in ln.error


def test_unknown_person_and_gibberish():
    ln = one("Zoya cannot work Monday")
    assert not ln.ok and "no staff member recognised" in ln.error
    ln = one("hello there")
    assert not ln.ok and "no rule recognised" in ln.error
    assert not one("Ananya cannot work").ok  # no day


def test_invalid_numbers_do_not_crash():
    ln = one("need 0 staff on Friday morning")
    assert not ln.ok and ln.error.startswith("invalid value")
    ln = one("at least 30 hours rest")
    assert not ln.ok and ln.error.startswith("invalid value")


def test_mixed_message_splits_and_keeps_going():
    text = "Ananya cannot work Wednesday night; keep total payroll under ₹45,000"
    lines = translate(text, context())
    assert [ln.ok for ln in lines] == [False, True]
    assert lines[1].constraints == [BudgetCap(amount=45000)]


def test_days_follow_the_problem_start_date():
    # 2013-01-01 was a Tuesday, so day 0 = Tuesday and Wednesday = day 1
    ln = one("Ananya cannot work Wednesday", start=date(2013, 1, 1))
    assert ln.constraints[0].day == 1
    ln = one("Ananya cannot work Tuesday", start=date(2013, 1, 1))
    assert ln.constraints[0].day == 0
    ln = one("Ananya cannot work Monday", start=date(2013, 1, 1))
    assert ln.constraints[0].day == 6


def test_split_messages_keeps_money_and_decimals_together():
    assert split_messages("payroll under Rs. 45,000. Ananya cannot work Friday") == [
        "payroll under Rs. 45,000",
        "Ananya cannot work Friday",
    ]
    assert split_messages("a\nb;c") == ["a", "b", "c"]


def test_apply_adds_only_parsed_rules_and_keeps_ids_unique():
    p = context()
    lines = translate("Ananya cannot work Friday\ngarbage words\nneed 2 staff Monday morning", p)
    p2 = apply(p, lines)
    assert [c.kind for c in p2.constraints] == ["unavailable", "require_staff"]
    assert len({c.id for c in p2.constraints}) == 2
    assert p.constraints == []  # original untouched
    again = apply(p2, translate("Priya cannot work Sunday", p2))
    assert len({c.id for c in again.constraints}) == 3


def test_explain_report_lists_every_message():
    p = context()
    lines = translate("Ananya cannot work Friday\ngarbage words", p)
    report = "\n".join(explain(lines, p))
    assert 'OK    "Ananya cannot work Friday"' in report
    assert "-> Ananya unavailable Fri all day" in report
    assert 'SKIP  "garbage words"' in report and "reason:" in report


@pytest.mark.parametrize(
    "text",
    ["", "   ", ";;;", "\n\n"],
)
def test_empty_input_gives_no_lines(text):
    assert translate(text, context()) == []
