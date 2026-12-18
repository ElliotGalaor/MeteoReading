"""Year page: the peak day and the day furthest from the normal are written on the chart (#142)."""
from __future__ import annotations

import pandas as pd

from meteo.fmt import num
from meteo.i18n import fmt_date, t

KPI_DAY = {"Maximum": "idxmax", "Minimum": "idxmin", "Mean": "idxmax"}   # the day the fourth tile names


def peak_label(day: pd.Series, col: str) -> str:
    """"17 Jul, 41.2 °C": the same value and day as the tile, short enough for a phone."""
    return t("year.peak_label", date=fmt_date(day["date"], "day_month"), value=num(day[col], 1))


def peak_days(yr: pd.DataFrame, col: str, var: str) -> list[tuple[pd.Series, bool]]:
    """At most two days to label: the day of the tile, then the largest gap to the normal if it is another day.
    Each comes with True when the day is warmer than the normal (drawn warm) and False when it is colder."""
    if yr.empty:
        return []
    i_peak = getattr(yr[col], KPI_DAY[var])()
    days = [i_peak]
    i_gap = yr["anom"].abs().idxmax()
    if i_gap != i_peak:
        days.append(i_gap)
    return [(yr.loc[i], bool(yr.loc[i, "anom"] >= 0)) for i in days]
