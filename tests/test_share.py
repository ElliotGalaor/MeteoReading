"""Shareable links (#66): a link opens the page with its choices; a bad value falls back to the default."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
PAGE = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
from share import publish, restore

CITIES = ["Paris", "Lyon", "Brest"]
restore("city", "city", "Paris", valid=lambda v: v in CITIES)
restore("cities", "cities", ["Paris"], multi=True, valid=lambda v: 0 < len(v) <= 2 and set(v) <= set(CITIES))
restore("year", "year", 2022, parse=int, valid=lambda v: 1951 <= v <= 2025)
city = st.selectbox("City", CITIES, key="city")
cities = st.multiselect("Cities", CITIES, key="cities")
year = st.number_input("Year", 1951, 2025, key="year")
publish({{"city": city, "cities": cities, "year": year}})
"""


def page(tmp_path: Path, **params) -> AppTest:
    script = tmp_path / "page.py"
    script.write_text(PAGE, encoding="utf-8")
    at = AppTest.from_file(str(script))
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def test_a_link_opens_the_page_with_its_choices(tmp_path):
    at = page(tmp_path, city="Lyon", cities=["Brest", "Lyon"], year="2003")
    assert not at.exception
    assert at.selectbox[0].value == "Lyon"
    assert at.multiselect[0].value == ["Brest", "Lyon"]
    assert at.number_input[0].value == 2003


def test_bad_values_fall_back_to_the_defaults(tmp_path):
    at = page(tmp_path, city="Atlantis", cities=["Paris", "Lyon", "Brest"], year="nineteen")
    assert not at.exception
    assert at.selectbox[0].value == "Paris" and at.multiselect[0].value == ["Paris"]
    assert at.number_input[0].value == 2022


def test_every_run_sends_the_widget_values_to_the_browser(tmp_path):
    """#115, #122, #130, #132, #138, #140, #161, #185: on a first visit the browser may only see a later run's
    widgets (the width probe asks for a new run while the first one draws). A value kept in the session but not sent
    with the widget left the browser on the widget's own default (the first option, an empty picker), and the next
    click sent that default back."""
    at = page(tmp_path, city="Lyon")
    at.run()                                        # the run the browser sees
    assert at.selectbox[0].value == "Lyon" and at.multiselect[0].value == ["Paris"]
    for widget in (at.selectbox[0], at.multiselect[0], at.number_input[0]):
        assert widget.proto.set_value, widget


def test_a_choice_made_on_another_page_opens_this_one(tmp_path):
    """#154: the overview map sets the city before it opens "Explore a city"; the page keeps it, not its default."""
    script = tmp_path / "page.py"
    script.write_text(PAGE, encoding="utf-8")
    at = AppTest.from_file(str(script))
    at.session_state["cities"] = ["Brest"]
    at.run()
    assert at.multiselect[0].value == ["Brest"] and at.query_params["cities"] in (["Brest"], "Brest")


def test_the_choices_are_written_to_the_address(tmp_path):
    at = page(tmp_path)
    at.selectbox[0].select("Brest").run()
    assert at.query_params["city"] == "Brest"
    assert at.query_params["year"] == "2022"


REF_PAGE = """
import sys
sys.path.insert(0, {dash!r})
import streamlit as st
from share import publish, reference_control

ref = reference_control("ref", {{"1991-2020": (1991, 2020), "1961-1990": (1961, 1990)}})
st.write(f"period {{ref[0]}}-{{ref[1]}}")
publish({{"ref": None if ref == (1991, 2020) else f"{{ref[0]}}-{{ref[1]}}"}})
"""


def ref_page(tmp_path: Path, **params) -> AppTest:
    script = tmp_path / "ref_page.py"
    script.write_text(REF_PAGE.format(dash=str(DASHBOARD)), encoding="utf-8")
    at = AppTest.from_file(str(script))
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def test_the_reference_period_defaults_to_the_current_normal_and_follows_the_link(tmp_path):
    at = ref_page(tmp_path)
    assert not at.exception and at.markdown[0].value == "period 1991-2020"
    assert "ref" not in at.query_params
    at = ref_page(tmp_path, ref="1961-1990")
    assert at.markdown[0].value == "period 1961-1990"
    assert at.query_params["ref"] == ["1961-1990"] or at.query_params["ref"] == "1961-1990"


def test_a_bad_reference_period_in_the_link_falls_back_to_the_default(tmp_path):
    at = ref_page(tmp_path, ref="1900-1930")
    assert not at.exception and at.markdown[0].value == "period 1991-2020"


INTERRUPTED = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
from share import publish, restore

CITIES = ["Paris", "Lyon", "Brest"]
restore("city", "city", "Paris", valid=lambda v: v in CITIES)
if not st.session_state.get("drawn"):
    st.session_state["drawn"] = True
    st.session_state.pop("city")    # the first run is cut before the widget is drawn: its value is lost
    st.stop()
city = st.selectbox("City", CITIES, key="city")
publish({{"city": city}})
"""


def test_a_link_still_applies_when_the_first_run_is_cut_before_the_widgets(tmp_path):
    """#116: a fresh session opened on ?city=Lyon showed Paris because the link was marked as read too early."""
    script = tmp_path / "page.py"
    script.write_text(INTERRUPTED, encoding="utf-8")
    at = AppTest.from_file(str(script))
    at.query_params["city"] = "Lyon"
    at.run()
    assert not at.exception and not at.selectbox
    at.run()
    assert at.selectbox[0].value == "Lyon"
    assert at.query_params["city"] == "Lyon"


PIVOT_PAGE = """
import sys
sys.path.insert(0, {dash!r})
import pivot_page
pivot_page._filter_values = lambda dataset, key: []
pivot_page._year_range = lambda dataset: None
pivot_page._run = lambda *args: "stub"
pivot_page.page_pivot()
"""


def pivot(tmp_path: Path, **params) -> AppTest:
    script = tmp_path / "pivot.py"
    script.write_text(PIVOT_PAGE.format(dash=str(DASHBOARD)), encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=30)
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def test_pivot_switches_are_kept_in_the_address(tmp_path):
    at = pivot(tmp_path)
    assert not at.exception
    assert at.toggle[0].value and at.toggle[1].value
    assert "totals" not in at.query_params and "colour" not in at.query_params
    at.toggle[0].set_value(False).run()
    assert at.query_params["totals"] == "0" and "colour" not in at.query_params
    at.toggle[1].set_value(False).run()
    assert at.query_params["colour"] == "0"


def test_a_pivot_link_opens_with_the_switches_off(tmp_path):
    at = pivot(tmp_path, totals="0", colour="0")
    assert not at.exception
    assert not at.toggle[0].value and not at.toggle[1].value
    assert at.query_params["totals"] == "0"
    assert pivot(tmp_path, totals="nope").toggle[0].value


def test_the_overview_map_colours_by_trend_or_by_gap_and_the_link_keeps_the_choice(tmp_path):
    """#200: one control switches the map between the trend per decade and the gap between the periods."""
    import sys

    import pandas as pd

    sys.path.insert(0, str(DASHBOARD))
    from ui import map_colouring

    cities = pd.DataFrame({"city": ["A", "B"], "slope": [0.3, 0.5], "delta": [-0.2, 1.4]})
    values, cmin = map_colouring(cities, "slope")
    assert list(values) == [0.3, 0.5] and cmin == 0
    values, cmin = map_colouring(cities, "delta")
    assert list(values) == [-0.2, 1.4] and cmin == -0.2

    script = tmp_path / "map_page.py"
    script.write_text(f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
from share import publish, restore
restore("map_colour", "map", "slope", valid=lambda v: v in ("slope", "delta"))
colour = st.segmented_control("Colour by", ["slope", "delta"], required=True, key="map_colour")
publish({{"map": None if colour == "slope" else colour}})
""", encoding="utf-8")
    at = AppTest.from_file(str(script))
    at.query_params["map"] = "delta"
    at.run()
    assert at.session_state["map_colour"] == "delta"
    assert at.query_params["map"] == "delta"
