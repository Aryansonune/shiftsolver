"""End-to-end tests of the Streamlit page. Skipped unless Streamlit, LangGraph and OR-Tools exist.

They use a synthetic demand file ONLY as a test fixture, so no real dataset is needed in CI.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("langgraph")
pytest.importorskip("ortools")

from streamlit.testing.v1 import AppTest  # noqa: E402

from shiftsolver.config import Settings  # noqa: E402
from shiftsolver.sample import build_sample_problem, busiest_slot  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture
def data_file(tmp_path, monkeypatch):
    """Twelve weeks of hourly counts in the same layout as the UCI file (dteday, hr, cnt)."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2012-01-02", periods=24 * 7 * 12, freq="h")
    hours = np.asarray(idx.hour)
    base = 120 + 100 * np.clip(np.sin((hours - 6) / 24 * 2 * np.pi), -0.3, 1)
    cnt = np.clip(base * np.where(np.asarray(idx.day_of_week) >= 5, 0.8, 1.0), 5, None)
    noisy = (cnt + rng.normal(0, 8, len(idx))).astype(int)
    frame = pd.DataFrame({"dteday": idx.strftime("%Y-%m-%d"), "hr": hours, "cnt": noisy})
    path = tmp_path / "hour.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setenv("DATA_PATH", str(path))
    return path


def badge_texts(at):
    return [m.value for m in at.markdown if "STATUS:" in m.value]


def test_missing_data_shows_instructions(tmp_path, monkeypatch):
    import shiftsolver.data

    def offline(path):
        raise OSError("no network")

    monkeypatch.setattr(shiftsolver.data, "ensure_data", offline)
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "nope.csv"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("download failed" in e.value for e in at.error)


def test_normal_messages_give_a_verified_roster(data_file):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.button(key="solve").click().run()
    assert not at.exception
    assert any("0 Rule Violations" in b for b in badge_texts(at))
    assert at.session_state["scheduler"].pending() is None


def test_impossible_request_then_option_resolves(data_file):
    problem = build_sample_problem(Settings.from_env())
    day, shift, need = busiest_slot(problem)
    when = f"{problem.day_label(day).split()[0]} {shift}"
    n = len(problem.staff)
    text = f"Give {n - 3} out of {n} staff members {when} off, and require {need} staff on {when}."

    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_area(key="messages").set_value(text)
    at.button(key="solve").click().run()
    assert not at.exception
    assert any("INFEASIBLE" in b for b in badge_texts(at))
    assert at.session_state["scheduler"].pending() is not None

    at.button(key="opt_A").click().run()
    assert not at.exception
    assert any("0 Rule Violations" in b for b in badge_texts(at))
    assert at.session_state["scheduler"].pending() is None
