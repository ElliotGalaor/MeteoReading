"""The layout follows the width of the main column measured in the browser, not the user agent (#81)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
PAGE = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import streamlit as st
import ui
ui.measure_layout()
st.markdown(f"narrow={{ui.is_narrow()}} cards={{not ui.is_narrow(880)}} width={{ui.main_width()}}")
"""


def page(tmp_path: Path, width: int | None = None) -> AppTest:
    script = tmp_path / "page.py"
    script.write_text(PAGE, encoding="utf-8")
    at = AppTest.from_file(str(script))
    if width:
        at.session_state["main_width"] = width
    return at.run()


def test_before_the_browser_has_measured_a_computer_gets_the_wide_layout(tmp_path):
    at = page(tmp_path)
    assert not at.exception
    assert at.markdown[0].value == "narrow=False cards=True width=None"


def test_a_narrow_main_column_gets_the_narrow_layout(tmp_path):
    assert page(tmp_path, 560).markdown[0].value == "narrow=True cards=False width=560"     # a tablet, sidebar open
    assert page(tmp_path, 800).markdown[0].value == "narrow=False cards=False width=800"    # cards need 880 px
    assert page(tmp_path, 1120).markdown[0].value == "narrow=False cards=True width=1120"


def _choice_page(tmp_path: Path, width: int) -> AppTest:
    script = tmp_path / "choice.py"
    script.write_text(PAGE.replace('st.markdown(f"narrow', 'ui.choice_control("x", ["a", "b"], key="k")\nst.markdown(f"narrow'),
                      encoding="utf-8")
    at = AppTest.from_file(str(script))
    at.session_state["main_width"] = width
    return at.run()


def test_a_single_choice_row_wraps_on_a_narrow_screen_and_stays_segmented_on_a_wide_one(tmp_path):
    """Long French labels were cut off on a phone by the one-line segmented control (#113)."""
    narrow, wide = _choice_page(tmp_path, 390), _choice_page(tmp_path, 1120)
    assert not narrow.exception and not wide.exception
    assert narrow.get("button_group")[0].proto.style == narrow.get("button_group")[0].proto.PILLS
    assert wide.get("button_group")[0].proto.style == wide.get("button_group")[0].proto.SEGMENTED_CONTROL


def test_the_episodes_selector_of_the_date_page_is_not_squeezed_into_a_column():
    """Its French labels (389 px) overflowed the 354 px column at desktop width and one option was cut off (#157)."""
    source = (DASHBOARD / "date_page.py").read_text(encoding="utf-8")
    block = source.split('st.subheader(t("date.episodes"))')[1].split("_episodes(kind)")[0]
    assert "st.columns" not in block and "with c1" not in block


def test_the_probe_closes_the_phone_sidebar_when_the_page_changes():
    import sys
    sys.path.insert(0, str(DASHBOARD))
    import ui
    js = ui.LAYOUT_JS
    assert "location.pathname" in js and "stSidebarCollapseButton" in js and "innerWidth" in js
    assert "clearInterval(watch)" in js      # stopped when the component goes away
