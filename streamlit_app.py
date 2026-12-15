"""ShiftSolver web app.   Run:  streamlit run streamlit_app.py

Forecast next week's demand, paste staff messages in plain English, and get a roster that is
checked against every rule. If the rules clash, pick one of the verified options.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import streamlit as st

from shiftsolver.config import Settings
from shiftsolver.data import ensure_data
from shiftsolver.graph import Scheduler
from shiftsolver.sample import build_sample_problem, busiest_slot, sample_forecast
from shiftsolver.schema import BudgetCap, MaxHours, MinRest, Problem
from shiftsolver.viewmodel import (
    badge_html,
    cell_colours,
    coverage_table,
    required_table,
    roster_by_person,
    roster_by_slot,
)

st.set_page_config(page_title="ShiftSolver", page_icon="🗓️", layout="wide")
NOBODY = "(nobody)"
DEFAULT_MESSAGES = "Ananya cannot work Wednesday evening\nArjun would prefer Sunday off"


@st.cache_data(show_spinner="Forecasting next week's demand...")
def load(data_path: str, region: str):
    cfg = replace(Settings.from_env(), data_path=data_path, holiday_region=region)
    forecast = sample_forecast(cfg)
    problem = build_sample_problem(cfg, forecast)
    return problem.model_dump(mode="json"), forecast


def impossible_example(problem: Problem) -> str:
    day, shift, need = busiest_slot(problem)
    when = f"{problem.day_label(day).split()[0]} {shift}"
    n = len(problem.staff)
    return f"Give {n - 3} out of {n} staff members {when} off, and require {need} staff on {when}."


def show_roster(problem: Problem, assignments) -> None:
    by_person, by_slot, cover = st.tabs(["By person", "By shift", "Coverage"])
    with by_person:
        colours = cell_colours(problem)
        grid = roster_by_person(problem, assignments)
        st.dataframe(
            grid.style.map(lambda v: f"background-color: {colours.get(v, '')}"),
            column_config={"_index": st.column_config.Column("Staff", width="medium")},
        )
    with by_slot:
        st.dataframe(roster_by_slot(problem, assignments))
    with cover:
        st.dataframe(coverage_table(problem, assignments), hide_index=True)


def show_question(scheduler: Scheduler, question: dict) -> None:
    st.error("These rules cannot all be true at once:")
    st.markdown("\n".join(f"- {line}" for line in question["conflict"]))
    st.subheader("Pick a way forward")
    st.caption("Each option was re-solved and checked before being offered.")
    for option in question["options"]:
        left, right = st.columns([5, 1])
        left.markdown(f"**Option {option['label']}.** {option['summary']}")
        left.caption(f"Resulting payroll: Rs {option['cost']:,}")
        if right.button(f"Choose {option['label']}", key=f"opt_{option['label']}"):
            scheduler.choose(option["label"])
            st.rerun()
    if st.button("Keep my rules (cancel)", key="cancel"):
        scheduler.choose("cancel")
        st.rerun()


# ------------------------------------------------------------------------------------- page
st.title("🗓️ ShiftSolver")
st.caption("Forecast demand, describe constraints in plain English, get a verified roster.")

cfg = Settings.from_env()
if not Path(cfg.data_path).exists():
    try:
        with st.spinner("Downloading the demand dataset (first run only)..."):
            ensure_data(cfg.data_path)
    except Exception as exc:  # noqa: BLE001 - show any network problem to the user
        st.error(f"Demand data not found at `{cfg.data_path}` and download failed: {exc}")
        st.stop()

HOLIDAY_CALENDARS = {"US federal holidays": "US", "Indian public holidays": "IN"}

with st.sidebar:
    st.header("Demand forecast")
    calendar = st.selectbox("Holiday calendar", list(HOLIDAY_CALENDARS), key="calendar")
    st.caption(
        "The sample demand data is from Washington DC, so the US calendar fits it best. "
        "Pick the calendar that matches where your own demand data comes from."
    )

problem_data, forecast = load(cfg.data_path, HOLIDAY_CALENDARS[calendar])
base = Problem.model_validate(problem_data)

with st.sidebar:
    st.header("Policy")
    max_hours = st.number_input("Max hours per person per week", 8, 60, 40, step=4, key="max_hours")
    min_rest = st.number_input("Minimum rest between days (hours)", 0, 24, 11, key="min_rest")
    cap = st.number_input("Weekly payroll cap, Rs (0 = none)", 0, 10_000_000, 0, 5000, key="cap")
    st.header("Messages")
    sender = st.selectbox("Who is writing ('I ...')?", [NOBODY, *base.staff_ids], key="sender")
    st.caption(
        f"{len(base.staff)} staff. Shifts: "
        + ", ".join(f"{n} {a:02d}-{b:02d}" for n, (a, b) in base.shifts.items())
    )

st.subheader("Forecast demand, next 7 days")
st.line_chart(forecast, height=200)
with st.expander("Headcount the forecast requires"):
    st.dataframe(required_table(base))

st.subheader("Staff messages")
if "messages" not in st.session_state:
    st.session_state["messages"] = DEFAULT_MESSAGES
st.text_area("One message per line", key="messages", height=120)
st.button(
    "Load an impossible example",
    key="example",
    on_click=lambda: st.session_state.update(messages=impossible_example(base)),
)

if st.button("Forecast & Solve", type="primary", key="solve"):
    rules = [MaxHours(hours=int(max_hours)), MinRest(hours=int(min_rest))]
    if cap:
        rules.append(BudgetCap(amount=int(cap)))
    problem = Problem(
        staff=base.staff,
        shifts=base.shifts,
        demand=base.demand,
        constraints=rules,
        start_date=base.start_date,
    )
    scheduler = Scheduler()
    with st.spinner("Solving and verifying..."):
        scheduler.start(problem, st.session_state["messages"], None if sender == NOBODY else sender)
    st.session_state["scheduler"] = scheduler

scheduler = st.session_state.get("scheduler")
if scheduler is None:
    st.info("Press **Forecast & Solve** to build the roster.")
    st.stop()

values = scheduler.values
problem = Problem.model_validate(values["problem"])
result = values["result"]

if values.get("parse_report"):
    with st.expander("What I understood from the messages", expanded=True):
        st.code("\n".join(values["parse_report"]), language=None)

st.markdown(badge_html(result), unsafe_allow_html=True)
question = scheduler.pending()
if question is not None:
    show_question(scheduler, question)
elif values["outcome"] == "SOLVED":
    st.caption(
        f"{len(result['assignments'])} shifts rostered. Every rule was re-checked by an "
        "independent verifier, not just the solver."
    )
    show_roster(problem, [tuple(a) for a in result["assignments"]])
elif values["outcome"] == "CANCELLED":
    st.warning("No change was made. Edit the messages or policy and solve again.")
else:
    st.warning(f"Could not produce a verified roster ({values['outcome']}).")

with st.expander("Step-by-step log"):
    st.markdown("\n".join(f"{i}. {h}" for i, h in enumerate(values["history"], 1)))
