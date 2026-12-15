"""Display-logic tests (pure pandas, no Streamlit)."""

import pytest

from shiftsolver.schema import Demand, Problem, RequireStaff, Staff
from shiftsolver.viewmodel import (
    badge_html,
    cell_colours,
    coverage_table,
    required_table,
    roster_by_person,
    roster_by_slot,
    shift_codes,
)


def make(shifts=None, constraints=None):
    shifts = shifts or {"morning": (6, 14), "evening": (14, 22)}
    return Problem(
        staff=[Staff(id="Ananya", hourly_rate=100), Staff(id="Rohan", hourly_rate=200)],
        shifts=shifts,
        demand=[Demand(day=d, shift=sh, required=1) for d in range(7) for sh in shifts],
        constraints=constraints or [],
    )


ROSTER = [("Ananya", 0, "morning"), ("Rohan", 0, "evening"), ("Ananya", 1, "morning")]


def test_shift_codes_use_three_letters_unless_they_clash():
    assert shift_codes(make()) == {"morning": "mor", "evening": "eve"}
    clash = make({"morning": (6, 12), "mornings": (12, 18)})
    assert shift_codes(clash) == {"morning": "morning", "mornings": "mornings"}


def test_roster_by_person_marks_cells_and_totals():
    df = roster_by_person(make(), ROSTER)
    assert list(df.index) == ["Ananya", "Rohan"]
    assert df.shape == (2, 14 + 3)
    assert df.loc["Ananya", "Mon mor"] == "mor"
    assert df.loc["Rohan", "Mon eve"] == "eve"
    assert df.loc["Rohan", "Mon mor"] == ""
    assert df.loc["Ananya", ["Shifts", "Hours", "Pay (Rs)"]].tolist() == [2, 16, 1600]
    assert df.loc["Rohan", ["Shifts", "Hours", "Pay (Rs)"]].tolist() == [1, 8, 1600]


def test_roster_by_slot_lists_names_per_shift_and_day():
    df = roster_by_slot(make(), ROSTER + [("Rohan", 0, "morning")])
    assert list(df.index) == ["morning", "evening"] and list(df.columns)[0] == "Mon"
    assert df.loc["morning", "Mon"] == "Ananya, Rohan"
    assert df.loc["evening", "Mon"] == "Rohan"
    assert df.loc["evening", "Tue"] == ""


def test_required_and_coverage_use_the_higher_of_forecast_and_requirement():
    p = make(constraints=[RequireStaff(day=2, shift="evening", count=2)])
    need = required_table(p)
    assert need.loc["evening", "Wed"] == 2 and need.loc["morning", "Wed"] == 1

    cov = coverage_table(p, ROSTER)
    row = cov[(cov["Day"] == "Wed") & (cov["Shift"] == "evening")].iloc[0]
    assert (row["Needed"], row["Rostered"], row["Status"]) == (2, 0, "SHORT")
    ok = cov[(cov["Day"] == "Mon") & (cov["Shift"] == "morning")].iloc[0]
    assert ok["Status"] == "OK"
    assert len(cov) == 14


def test_day_labels_follow_the_start_date():
    from datetime import date

    p = make()
    p.start_date = date(2013, 1, 1)  # a Tuesday
    assert list(roster_by_slot(p, []).columns)[:2] == ["Tue 1/1", "Wed 2/1"]


def test_cell_colours_cover_every_code():
    p = make()
    assert set(cell_colours(p)) == set(shift_codes(p).values())


@pytest.mark.parametrize(
    ("result", "colour"),
    [
        ({"verified": True, "status": "OPTIMAL", "badge": "STATUS: OPTIMAL | 0 Rule"}, "#d1e7dd"),
        ({"verified": False, "status": "INFEASIBLE", "badge": "STATUS: INFEASIBLE"}, "#f8d7da"),
        ({"verified": False, "status": "UNKNOWN", "badge": "STATUS: UNKNOWN"}, "#fff3cd"),
    ],
)
def test_badge_colour_matches_state(result, colour):
    html = badge_html(result)
    assert colour in html and result["badge"] in html


def test_badge_escapes_html():
    html = badge_html({"verified": False, "status": "X", "badge": "<script>alert(1)</script>"})
    assert "<script>" not in html and "&lt;script&gt;" in html
