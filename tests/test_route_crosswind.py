"""Route weather: the crosswind can colour the map and is drawn on the wind chart (#207)."""
from __future__ import annotations

import pytest

from meteo import i18n


@pytest.fixture(autouse=True)
def reset_language():
    previous = i18n._provider
    i18n.set_provider(None)
    yield
    i18n.set_provider(previous)


def test_map_can_be_coloured_by_crosswind(monkeypatch):
    monkeypatch.syspath_prepend("dashboard")
    from route_page import MAP_COLOURS

    assert MAP_COLOURS["Crosswind"][0] == "crosswind"
    assert MAP_COLOURS["Crosswind"][2] == "km/h"


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_crosswind_texts_exist_in_both_languages(lang):
    import tomllib
    from pathlib import Path

    route = tomllib.loads(Path(f"meteo/locales/{lang}.toml").read_text(encoding="utf-8"))["route"]
    for key in ("colour_Crosswind", "crosswind_name", "crosswind_hover"):
        assert route[key]
    assert "customdata[11]" in route["map_hover"]
