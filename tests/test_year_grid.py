"""Year page, "All years" view (#117): one column per year, 365 rows, blank where there is no measure."""
from __future__ import annotations

import numpy as np
import pandas as pd

from meteo.climatology import doy_climatology, year_day_grid


def daily() -> pd.DataFrame:
    dates = pd.date_range("2000-01-01", "2004-12-31")
    d = pd.DataFrame({"date": dates, "tx": 10.0})
    d.loc[d["date"].dt.year == 2004, "tx"] += 2
    return d.drop(d[(d["date"] >= "2002-03-01") & (d["date"] <= "2002-03-05")].index)


def test_grid_has_365_rows_and_one_column_per_year():
    d = daily()
    clim = doy_climatology(d, "tx", (2000, 2003))
    grid = year_day_grid(d, "tx", clim, 2000, 2004)
    assert grid.shape == (365, 5)
    assert list(grid.columns) == [2000, 2001, 2002, 2003, 2004]


def test_gap_is_value_minus_normal_and_missing_days_are_blank_not_zero():
    d = daily()
    clim = doy_climatology(d, "tx", (2000, 2003))
    grid = year_day_grid(d, "tx", clim, 2000, 2004)
    assert np.isclose(grid.loc[100, 2004], 2.0)
    assert grid.loc[100, 2001] == 0
    assert grid.loc[60:64, 2002].isna().all()          # 1-5 March 2002, not measured
    assert grid.loc[65, 2002] == 0
