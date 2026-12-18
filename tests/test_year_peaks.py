"""Year page: the peak day is written on the chart, with the value of the tile (#142)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

from year_peaks import peak_days, peak_label  # noqa: E402

from meteo import i18n  # noqa: E402


def year_frame() -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", "2022-12-31")
    yr = pd.DataFrame({"date": dates, "tx": 15.0, "mean": 15.0})
    yr.loc[yr["date"] == "2022-07-17", "tx"] = 41.2
    yr.loc[yr["date"] == "2022-02-03", "tx"] = 2.0
    yr["anom"] = yr["tx"] - yr["mean"]
    return yr


@pytest.fixture(autouse=True)
def english():
    i18n.set_provider(lambda: "en")
    yield
    i18n.set_provider(None)


def test_the_hottest_day_is_labelled_with_the_tile_value():
    (day, warm), = peak_days(year_frame(), "tx", "Maximum")[:1]
    assert warm is True
    assert peak_label(day, "tx") == "17 Jul, 41.2 °C"


def test_the_largest_gap_is_added_only_when_it_is_another_day():
    days = peak_days(year_frame(), "tx", "Maximum")
    assert len(days) == 1                      # the hottest day is also the largest gap (26.2 > 13)
    yr = year_frame()
    yr.loc[yr["date"] == "2022-02-03", "tx"] = -20.0
    yr["anom"] = yr["tx"] - yr["mean"]
    days = peak_days(yr, "tx", "Maximum")
    assert [peak_label(d, "tx") for d, _ in days] == ["17 Jul, 41.2 °C", "3 Feb, −20.0 °C"]
    assert [warm for _, warm in days] == [True, False]


def test_the_coldest_night_is_the_tile_day_for_minimum():
    yr = year_frame().rename(columns={"tx": "tn"})
    (day, warm), *_ = peak_days(yr, "tn", "Minimum")
    assert day["date"] == pd.Timestamp("2022-02-03") and warm is False


def test_the_label_is_in_french_in_a_french_page():
    i18n.set_provider(lambda: "fr")
    (day, _), *_ = peak_days(year_frame(), "tx", "Maximum")
    assert peak_label(day, "tx").startswith("17 juil")
