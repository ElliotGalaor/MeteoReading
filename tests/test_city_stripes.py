"""City stripes on the overview (#94): one row per city, warmest trend first, anomalies vs the reference period."""
from __future__ import annotations

import pandas as pd

from meteo.stats import city_stripes


def yearly() -> pd.DataFrame:
    rows = []
    for city, base, step in [("A", 10.0, 0.0), ("B", 12.0, 0.1), ("C", 11.0, 0.3)]:
        for i, year in enumerate(range(2000, 2010)):
            rows.append(dict(city=city, year=year, tmean=base + step * i))
    return pd.DataFrame(rows)


def test_one_row_per_city_ordered_by_trend_then_name():
    slopes = pd.Series({"A": 0.0, "B": 0.1, "C": 0.3, "D": 0.1})
    y = pd.concat([yearly(), yearly().query("city == 'B'").assign(city="D")])
    grid = city_stripes(y, (2000, 2004), slopes)
    assert list(grid.index) == ["C", "B", "D", "A"]
    assert list(grid.columns) == list(range(2000, 2010))


def test_values_are_anomalies_against_each_citys_own_reference_mean():
    grid = city_stripes(yearly(), (2000, 2004), pd.Series({"A": 0.0, "B": 0.1, "C": 0.3}))
    assert grid.loc["A"].abs().max() == 0
    assert abs(grid.loc["C", 2000:2004].mean()) < 1e-9
    assert grid.loc["C", 2009] > grid.loc["B", 2009] > 0
