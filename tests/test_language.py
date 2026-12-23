"""Language switch (#68): a link chooses the language, switching keeps the page's choices and its link."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
PAGE = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
import language
from share import publish, restore
from ui import t, num
language.setup()
CITIES = ["Paris", "Lyon", "Brest"]
restore("city", "city", "Paris", valid=lambda v: v in CITIES)
restore("mode", "display", "Values", valid=lambda v: v in ("Values", "Anomaly"))
city = st.selectbox(t("common.city"), CITIES, key="city")
mode = st.segmented_control(t("city.display"), ["Values", "Anomaly"], key="mode", required=True,
                            format_func=lambda v: t(f"city.{{v}}"))
publish({{"city": city, "display": mode}})
st.markdown(t("app.nav_city") + " · " + num(1234.5, 1))
with st.sidebar:
    language.picker()
"""


def page(tmp_path: Path, **params) -> AppTest:
    script = tmp_path / "page.py"
    script.write_text(PAGE, encoding="utf-8")
    at = AppTest.from_file(str(script))
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def test_a_link_opens_the_page_in_french(tmp_path):
    at = page(tmp_path, lang="fr", city="Lyon")
    assert not at.exception
    assert at.selectbox[0].label == "Ville" and at.selectbox[0].value == "Lyon"
    assert at.markdown[0].value == "Explorer une ville · 1 234,5"


def test_switching_language_keeps_the_choices_and_the_link(tmp_path):
    at = page(tmp_path, lang="en")
    at.selectbox[0].select("Brest").run()
    at.button_group[0].set_value("Anomaly").run()
    at.button_group[1].set_value("fr").run()           # the language switch of the sidebar
    assert not at.exception
    assert at.selectbox[0].label == "Ville" and at.selectbox[0].value == "Brest"
    assert at.session_state["mode"] == "Anomaly"
    assert at.query_params["city"] == "Brest" and at.query_params["display"] == "Anomaly"
    at.button_group[1].set_value("en").run()
    assert at.selectbox[0].label == "City" and at.selectbox[0].value == "Brest"
    assert at.markdown[0].value == "Explore a city · 1,234.5"


def test_an_unknown_language_falls_back_to_the_browser_one(tmp_path):
    at = page(tmp_path, lang="de")
    assert not at.exception
    assert at.session_state["lang"] in ("en", "fr")


HELD = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
import language
from ui import t
language.setup()
st.session_state.setdefault("rows", ["city"])
language.restore_after_switch("rows")
rows = st.multiselect(t("pivot.rows"), ["city", "year"], key="rows")
language.remember("rows", rows)
st.write(len(rows))
"""


def test_a_multiselect_keeps_its_value_when_the_language_changes(tmp_path):
    """#152: the browser drops a widget whose label changed; the value is put back from the copy."""
    script = tmp_path / "held.py"
    script.write_text(HELD, encoding="utf-8")
    at = AppTest.from_file(str(script)).run()
    at.multiselect[0].set_value(["city", "year"]).run()
    at.session_state["rows"] = []                     # what the browser does to the old widget
    at.session_state["lang"] = "fr"
    at.run()
    assert at.multiselect[0].value == ["city", "year"]


HELD_NUMBER = HELD.replace('rows = st.multiselect(t("pivot.rows"), ["city", "year"], key="rows")',
                           'rows = st.number_input(t("extremes.min_length"), 3, 60, key="rows")').replace(
    'setdefault("rows", ["city"])', 'setdefault("rows", 7)')


def test_a_number_box_keeps_its_value_when_the_language_changes(tmp_path):
    """#166: the Extremes "Minimum length" box went back to 7 on a language switch."""
    script = tmp_path / "held_number.py"
    script.write_text(HELD_NUMBER, encoding="utf-8")
    at = AppTest.from_file(str(script)).run()
    at.number_input[0].set_value(12).run()
    at.session_state["rows"] = 7                      # what the browser does to the old widget
    at.session_state["lang"] = "fr"
    at.run()
    assert at.number_input[0].value == 12


HELD_SELECT = HELD.replace('rows = st.multiselect(t("pivot.rows"), ["city", "year"], key="rows")',
                           'rows = st.selectbox(t("common.indicator"), ["city", "year"], key="rows")').replace(
    'setdefault("rows", ["city"])', 'setdefault("rows", "city")')


def test_a_select_keeps_its_value_when_the_language_changes(tmp_path):
    """#182: the Extremes "Indicator" select went back to its first option on a language switch."""
    script = tmp_path / "held_select.py"
    script.write_text(HELD_SELECT, encoding="utf-8")
    at = AppTest.from_file(str(script)).run()
    at.selectbox[0].set_value("year").run()
    at.session_state["rows"] = None                   # what the browser does to the old widget
    at.session_state["lang"] = "fr"
    at.run()
    assert at.selectbox[0].value == "year"


def test_the_page_language_script_follows_the_language(tmp_path):
    """#156: <html lang> must say fr on French pages (it is "en" in Streamlit's static page)."""
    import sys

    sys.path.insert(0, str(DASHBOARD))
    import language

    assert "document.documentElement.lang = 'fr'" in language.page_language_script("fr")
    assert "document.documentElement.lang = 'en'" in language.page_language_script("en")
    app = (DASHBOARD / "app.py").read_text(encoding="utf-8")
    assert app.index("language.setup()") < app.index("language.mark_page_language()")


DATE_FIELD = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import datetime
import streamlit as st
import language
from ui import date_field
language.setup()
st.session_state.setdefault("day", datetime.date(2003, 8, 12))
date_field(st, "Date", "day")
"""


def test_a_date_field_changes_format_with_the_language(tmp_path):
    from datetime import date as _date
    """#194: the French field kept the year-first format once drawn; the widget is new for each language."""
    script = tmp_path / "date_field.py"
    script.write_text(DATE_FIELD, encoding="utf-8")
    at = AppTest.from_file(str(script)).run()
    assert at.date_input[0].proto.format == "YYYY-MM-DD"
    at.date_input[0].set_value(_date(2010, 1, 2)).run()
    at.session_state["lang"] = "fr"
    at.run()
    assert at.date_input[0].proto.format == "DD/MM/YYYY"
    assert at.date_input[0].value == _date(2010, 1, 2)
    assert at.session_state["day"] == _date(2010, 1, 2)
    assert at.date_input[0].key == "day__fr"
