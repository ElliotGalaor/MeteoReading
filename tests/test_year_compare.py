"""Year page: the "Compare with" select is disabled for rainfall, where it does nothing (#108)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
PAGE = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
from year_compare import NO_COMPARISON, compare_select

var = st.segmented_control("Variable", ["Maximum", "Rainfall"], key="v", default="Maximum")
compare_select(st.columns(2)[0], [NO_COMPARISON, "all", 2021], var == "Rainfall",
               st.session_state.get("view") == "all")
"""


def page(tmp_path: Path, variable: str) -> AppTest:
    script = tmp_path / "page.py"
    script.write_text(PAGE, encoding="utf-8")
    at = AppTest.from_file(str(script))
    at.session_state["v"] = variable
    return at.run()


def test_the_select_works_for_a_temperature(tmp_path):
    at = page(tmp_path, "Maximum")
    assert not at.exception
    assert at.selectbox(key="year_compare").disabled is False


def test_the_select_is_disabled_for_rainfall_and_keeps_its_choice(tmp_path):
    at = page(tmp_path, "Maximum")
    at.selectbox(key="year_compare").select("all").run()
    at.session_state["v"] = "Rainfall"
    at.run()
    box = at.selectbox(key="year_compare")
    assert box.disabled is True
    assert box.value == "all"


def test_nothing_chosen_is_a_real_option_not_the_streamlit_placeholder(tmp_path):
    at = page(tmp_path, "Maximum")
    box = at.selectbox(key="year_compare")
    assert box.index == 0                       # "None" is selected, so no "Choose an option" placeholder
    assert box.options[0] == "None"


def test_the_select_is_disabled_in_the_all_years_view_and_says_why(tmp_path):
    at = page(tmp_path, "Maximum")
    at.selectbox(key="year_compare").select("all").run()
    at.session_state["view"] = "all"
    at.run()
    box = at.selectbox(key="year_compare")
    assert box.disabled is True
    assert box.value == "all"
    assert box.help == "Only available in the One year view"


def test_the_other_years_fall_into_three_groups():
    """#164: before the reference period, the reference period, after it; an empty group is left out."""
    import sys
    sys.path.insert(0, str(DASHBOARD))
    from year_compare import periods

    assert periods(1951, (1991, 2020), 2026) == {"before": (1951, 1990), "ref": (1991, 2020), "after": (2021, 2026)}
    assert list(periods(1951, (1991, 2020), 2020)) == ["before", "ref"]
    assert periods(1951, (1961, 1990), 2026)["before"] == (1951, 1960)
