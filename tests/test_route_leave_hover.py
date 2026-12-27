"""Route weather: the departure tooltip shows a whole-number headwind share (#202)."""
from __future__ import annotations

import pandas as pd
import pytest

from meteo import i18n


def sweep() -> pd.DataFrame:
    ts = pd.Timestamp("2026-11-15 08:00", tz="UTC")
    return pd.DataFrame({
        "arrival": [ts, ts + pd.Timedelta(minutes=30)],
        "danger_level": ["Low", "Moderate"],
        "comfort_level": ["Pleasant", "Mixed"],
        "rain_mm": [0.0, 1.25],
        "headwind_share": [0.87, 0.875],
        "dark_hours": [0.0, 0.5],
    })


@pytest.fixture(autouse=True)
def reset_language():
    previous = i18n._provider
    i18n.set_provider(None)
    yield
    i18n.set_provider(previous)


@pytest.fixture
def leave_customdata(monkeypatch):
    monkeypatch.syspath_prepend("dashboard")
    from route_page import _leave_customdata

    return _leave_customdata


def test_headwind_share_is_a_whole_number_in_the_tooltip(leave_customdata):
    data = leave_customdata(sweep(), "Europe/Paris")
    assert list(data[:, 4]) == ["87", "88"]
    assert all(isinstance(v, str) for row in data for v in row)


def test_french_tooltip_uses_a_narrow_no_break_space_before_percent(leave_customdata):
    i18n.set_provider(lambda: "fr")
    data = leave_customdata(sweep(), "Europe/Paris")
    assert list(data[:, 4]) == ["87", "88"]
    assert "vent de face sur %{customdata[4]}\u202f%" in i18n.t("route.leave_hover_comfort")
