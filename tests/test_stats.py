"""Tests of the statistical and formatting functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meteo.download import discover_resources
from meteo.fmt import num, signed, verdict
from meteo.stats import anomalies, composite, daily_outliers, record_counts, seasonal, trend, trend_line


def test_trend_recovers_the_slope():
    rng = np.random.default_rng(0)
    years = np.arange(1951, 2026)
    values = 0.03 * years + rng.normal(0, 0.2, len(years))   # 0.3 °C per decade
    t = trend(years, values)
    assert t.slope == pytest.approx(0.3, abs=0.05)
    assert t.ci_low < 0.3 < t.ci_high
    assert t.significant


def test_no_trend_in_noise():
    rng = np.random.default_rng(1)
    t = trend(np.arange(1951, 2026), rng.normal(0, 1, 75))
    assert not t.significant


def test_trend_line_has_the_slope_the_trend_reports():
    """#149: the dashed line on the city chart is the same trend as the figure under it."""
    years = np.arange(1951, 2026)
    rng = np.random.default_rng(1)
    values = 12 + 0.03 * (years - 1951) + rng.normal(0, 0.4, len(years))
    values[5] = np.nan
    (x0, x1), (y0, y1) = trend_line(years, values)
    assert (x0, x1) == (1951, 2025)
    assert (y1 - y0) / (x1 - x0) * 10 == pytest.approx(trend(years, values).slope)
    assert trend_line(years[:9], values[:9]) is None      # too short: no line, as the figure says "too short"


def test_trend_rejects_short_series():
    with pytest.raises(ValueError):
        trend([2020, 2021, 2022], [1, 2, 3])


def test_anomalies_average_zero_over_reference():
    df = pd.DataFrame({"city": ["A"] * 4 + ["B"] * 4, "year": [2000, 2001, 2002, 2003] * 2,
                       "t": [10, 12, 14, 16, 20, 22, 24, 26]})
    out = anomalies(df, ["t"], (2000, 2001))
    assert out.loc[out["year"].between(2000, 2001), "t_anom"].abs().sum() == pytest.approx(1 + 1 + 1 + 1)
    assert out.loc[(out["city"] == "B") & (out["year"] == 2003), "t_anom"].item() == pytest.approx(5)


def test_relative_anomalies_with_several_keys():
    df = pd.DataFrame({"city": ["A", "A", "A", "A"], "season": ["Summer", "Summer", "Winter", "Winter"],
                       "year": [2000, 2001, 2000, 2001], "rr": [100, 150, 200, 200]})
    out = anomalies(df, ["rr"], (2000, 2001), by=["city", "season"], relative=True)
    assert out["rr_anom"].tolist() == pytest.approx([-20, 20, 0, 0])


def test_composite_skips_incomplete_years():
    df = pd.DataFrame({"city": list("ABCDE") + list("AB"), "year": [2000] * 5 + [2001] * 2,
                       "x_anom": [1, 2, 3, 4, 5, 10, 10]})
    res = composite(df, "x_anom")
    assert list(res.index) == [2000]
    assert res.loc[2000] == 3


def test_winter_groups_december_with_next_year():
    rows = [{"city": "A", "year": y, "month": m, "tmean": float(m), "valid_temp": True}
            for y in (2000, 2001) for m in range(1, 13)]
    s = seasonal(pd.DataFrame(rows))
    winter_2001 = s[(s["season"] == "Winter") & (s["year"] == 2001)]["tmean"].item()
    assert winter_2001 == pytest.approx((12 + 1 + 2) / 3)          # Dec 2000 + Jan and Feb 2001
    assert s[(s["season"] == "Winter") & (s["year"] == 2000)].empty  # Dec 1999 missing


def test_records_in_a_warming_climate():
    dates = pd.date_range("1951-01-01", "2010-12-31", freq="D")
    trend_c = (dates.year - 1951) * 0.05
    daily = pd.DataFrame({"city": "A", "date": dates, "tx": 20 + trend_c, "tn": 10 + trend_c})
    rc = record_counts(daily, 1951)
    assert rc["hot"].sum() > 0 and rc["cold"].sum() == 0


def test_unusual_day_detected():
    dates = pd.date_range("1991-01-01", "2020-12-31", freq="D")
    rng = np.random.default_rng(2)
    t = 12 + 8 * np.sin(2 * np.pi * dates.day_of_year / 365) + rng.normal(0, 2, len(dates))
    daily = pd.DataFrame({"city": "A", "date": dates, "tmean": t})
    daily.loc[daily["date"] == "2010-01-15", "tmean"] += 25
    hot, _, _ = daily_outliers(daily, (1991, 2020), top=1)
    assert hot["date"].iloc[0] == pd.Timestamp("2010-01-15")


def test_file_discovery():
    payload = {"resources": [
        {"url": "https://x/Q_06_previous-1950-2024_RR-T-Vent.csv.gz", "filesize": 10},
        {"url": "https://x/Q_06_latest-2025-2026_RR-T-Vent.csv.gz", "filesize": 5},
        {"url": "https://x/Q_06_previous-1950-2024_autres-parametres.csv.gz", "filesize": 7},
        {"url": "https://x/Q_13_previous-1950-2024_RR-T-Vent.csv.gz", "filesize": 9},
        {"url": "https://x/Q_2A_avant-1949_RR-T-Vent.csv.gz", "filesize": 3},
    ]}
    res = discover_resources(payload, ["06"], ["previous", "latest"])
    assert [(r.dep, r.period) for r in res] == [("06", "latest"), ("06", "previous")]
    assert len(discover_resources(payload, "all", ["previous", "latest", "avant"])) == 4


def test_number_formatting():
    assert num(0.3315, 2) == "0.33"
    assert num(25026059, 0) == "25,026,059"
    assert signed(-1.24, 1) == "−1.2"
    assert signed(0.5, 1) == "+0.5"
    assert verdict({"significant": False, "mk_p_value": 0.07}) == "borderline significant"


def test_top_years_ranks_highest_and_lowest_and_shares_ties():
    from meteo.stats import top_years
    s = pd.DataFrame({"year": [2000, 2001, 2002, 2003, 2004, 2005],
                      "x": [10.0, 12.0, 12.0, np.nan, 8.0, 11.0]})
    high = top_years(s, "x", n=4)
    assert list(high["year"]) == [2001, 2002, 2005, 2000]      # the missing 2003 is left out
    assert list(high["rank"]) == [1, 1, 3, 4]                   # a tie shares its rank
    low = top_years(s, "x", n=2, highest=False)
    assert list(low["year"]) == [2004, 2000] and list(low["rank"]) == [1, 2]
