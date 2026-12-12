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


def test_card_keeps_numbers_with_their_units():
    """A value never wraps away from its unit or label ("~4" / "mm", "Frost" / "15%") (#124)."""
    import tomllib
    for lang in ("en", "fr"):
        data = tomllib.loads((DASHBOARD.parent / "meteo" / "locales" / f"{lang}.toml").read_text(encoding="utf-8"))
        pred = data["pred"]
        assert "~{mm} mm" in pred["chance"]
        assert " {pct}" in pred["risk_frost"]
        assert " {pct}" in pred["risk_hot"]
