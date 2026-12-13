"""The "Compare with" select of the year page: drawn disabled for rainfall, where nothing can be compared (#108)."""
from __future__ import annotations

from meteo.i18n import t

NO_COMPARISON = "none"   # a string, not None: Streamlit draws its own English placeholder for a None value (#136)


def compare_select(column, options: list, rainfall: bool):
    """Draw the select in `column`; for rainfall it is disabled and says why. The stored choice is kept."""
    choice = column.selectbox(t("year.compare"), options, key="year_compare", disabled=rainfall,
                              help=t("year.compare_not_rain") if rainfall else None,
                              format_func=lambda c: t("year.compare_none") if c == NO_COMPARISON else
                              t("year.compare_all") if c == "all" else str(c))
    return None if choice == NO_COMPARISON else choice
