"""The "Compare with" select of the year page: drawn disabled for rainfall, where nothing can be compared (#108)."""
from __future__ import annotations

from meteo.i18n import t


def compare_select(column, options: list, rainfall: bool):
    """Draw the select in `column`; for rainfall it is disabled and says why. The stored choice is kept."""
    return column.selectbox(t("year.compare"), options, key="year_compare", disabled=rainfall,
                            help=t("year.compare_not_rain") if rainfall else None,
                            format_func=lambda c: t("year.compare_none") if c is None else
                            t("year.compare_all") if c == "all" else str(c))
