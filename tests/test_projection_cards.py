"""The seven day cards line up in every language: the date line never wraps (#100)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASHBOARD))

import projection_page  # noqa: E402


class _Capture:
    def __init__(self):
        self.html: list[str] = []

    def markdown(self, body, **_):
        self.html.append(body)


def _day() -> pd.Series:
    return pd.Series({"date": pd.Timestamp("2026-12-12"), "tx": 8.0, "tn": 2.0, "tx_low": 5.0, "tx_high": 11.0,
                      "tn_low": 0.0, "tn_high": 4.0, "p_rain": 0.2, "rain_mm": 1.0, "p_frost": 0.0, "p_hot": 0.0})


def test_card_date_is_a_single_non_wrapping_line(monkeypatch):
    cap = _Capture()
    monkeypatch.setattr(projection_page, "st", cap)
    projection_page._card(_day(), pd.Timestamp("2026-12-08"))
    assert "<div class='pj-day'>" in cap.html[0]
    assert "<div class='pj-when'>" in cap.html[0]
    assert "**" not in cap.html[0]


def test_card_date_css_forbids_wrapping():
    src = (DASHBOARD / "projection_page.py").read_text(encoding="utf-8")
    rule = src.split(".pj-day {{")[1].split("}}")[0]
    assert "white-space: nowrap" in rule


def test_card_date_font_fits_the_longest_french_label():
    """"ven. 1er janv." needs ~89 px at 0.95 rem but a card is ~84 px wide, so the font must be at most 0.88 rem (#226)."""
    import re
    src = (DASHBOARD / "projection_page.py").read_text(encoding="utf-8")
    rule = src.split(".pj-day {{")[1].split("}}")[0]
    assert float(re.search(r"font-size: ([\d.]+)rem", rule).group(1)) <= 0.88


def test_card_keeps_numbers_with_their_units():
    """A value never wraps away from its unit or label ("~4" / "mm", "Frost" / "15%") (#124)."""
    import tomllib
    for lang in ("en", "fr"):
        data = tomllib.loads((DASHBOARD.parent / "meteo" / "locales" / f"{lang}.toml").read_text(encoding="utf-8"))
        pred = data["pred"]
        assert "~{mm} mm" in pred["chance"]
        assert " {pct}" in pred["risk_frost"]
        assert " {pct}" in pred["risk_hot"]


def test_reliability_falls_with_the_lead_and_has_words(monkeypatch):
    """Each day shows a reliability level, lower when less of today's gap is kept (#125)."""
    monkeypatch.setattr(projection_page, "t", lambda key, **kw: key)
    levels = [projection_page._reliability(pd.Series({"tx_kept": k})) for k in (0.9, 0.3, 0.05, -0.1)]
    assert [x.split()[-1] for x in levels] == ["pred.reliability_reliable", "pred.reliability_fair",
                                               "pred.reliability_loose", "pred.reliability_loose"]
    assert all(x.startswith(":material/") for x in levels)


def test_card_and_phone_line_show_reliability(monkeypatch):
    cap = _Capture()
    monkeypatch.setattr(projection_page, "st", cap)
    day = _day()
    day["tx_kept"] = 0.9
    projection_page._card(day, pd.Timestamp("2026-12-08"))
    assert any("Reliable" in h for h in cap.html)


def test_reliability_words_in_both_languages():
    import tomllib
    for lang in ("en", "fr"):
        data = tomllib.loads((DASHBOARD.parent / "meteo" / "locales" / f"{lang}.toml").read_text(encoding="utf-8"))
        pred = data["pred"]
        assert all(pred[f"reliability_{k}"] for k in ("reliable", "fair", "loose"))
        assert "{high}" in pred["how"] and "{fair}" in pred["how"] and pred["col_kept"]
