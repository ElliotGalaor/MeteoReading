"""Text description of a chart (#197): hidden text before the chart that a screen reader reads, in both languages."""
from __future__ import annotations

import tomllib
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "dashboard"
PAGE = f"""
import sys
sys.path.insert(0, {str(DASHBOARD)!r})
import plotly.graph_objects as go
import language
from ui import chart, inject_css
language.setup()
fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
chart(fig, 200, "Title", summary="Line chart of <b>x</b> against y: it rises.")
chart(fig, 200, "No summary")
"""


def run(tmp_path: Path) -> AppTest:
    script = tmp_path / "page.py"
    script.write_text(PAGE.replace("from ui import chart, inject_css", "from ui import chart"), encoding="utf-8")
    return AppTest.from_file(str(script)).run()


def test_the_summary_is_hidden_text_before_the_chart_and_is_escaped(tmp_path):
    at = run(tmp_path)
    assert not at.exception
    html = [m.value for m in at.markdown]
    hidden = [h for h in html if "sr-only" in h]
    assert hidden == ["<div class='sr-only'>Line chart of &lt;b&gt;x&lt;/b&gt; against y: it rises.</div>"]
    assert html.index(hidden[0]) == 1   # right after the title, before the chart


def test_a_chart_without_summary_adds_nothing(tmp_path):
    at = run(tmp_path)
    assert sum("sr-only" in m.value for m in at.markdown) == 1


def test_the_hidden_text_style_is_defined():
    assert ".sr-only" in (DASHBOARD / "ui.py").read_text(encoding="utf-8")


def test_every_page_summary_exists_in_both_languages():
    keys = {"overview": ["sum_stripes", "sum_city_stripes", "sum_trend", "sum_map"],
            "city": ["sum_main", "sum_cycle", "sum_climate", "sum_climate_compare"],
            "pred": ["sum_temp", "sum_rain", "sum_skill"],
            "extremes": ["sum_heat", "sum_then", "sum_records"]}
    for lang in ("en", "fr"):
        cat = tomllib.loads((ROOT / "meteo" / "locales" / f"{lang}.toml").read_text(encoding="utf-8"))
        for sec, names in keys.items():
            for name in names:
                assert cat[sec][name].strip(), (lang, sec, name)


def test_the_extremes_charts_pass_a_summary():
    src = (DASHBOARD / "app.py").read_text(encoding="utf-8")
    for key in ("extremes.sum_heat", "extremes.sum_then", "extremes.sum_records"):
        assert f't("{key}"' in src
