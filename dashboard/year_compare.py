"""The "Compare with" select of the year page: drawn disabled for rainfall, where nothing can be compared (#108)."""
from __future__ import annotations

from meteo.i18n import t

NO_COMPARISON = "none"   # a string, not None: Streamlit draws its own English placeholder for a None value (#136)


def periods(start: int, ref: tuple[int, int], last: int) -> dict[str, tuple[int, int]]:
    """The groups of years of the "All other years" view (#164): before the reference period, the reference period
    and after it, each drawn in its own colour; a group with no year is left out."""
    groups = {"before": (start, ref[0] - 1), "ref": (max(start, ref[0]), min(last, ref[1])), "after": (ref[1] + 1, last)}
    return {k: (lo, hi) for k, (lo, hi) in groups.items() if lo <= hi}


def compare_select(column, options: list, rainfall: bool, all_years: bool = False):
    """Draw the select in `column`; for rainfall, or in the "All years" view, it is disabled and says why.
    The stored choice is kept."""
    why = "compare_not_rain" if rainfall else "compare_not_all" if all_years else None
    choice = column.selectbox(t("year.compare"), options, key="year_compare", disabled=why is not None,
                              help=t(f"year.{why}") if why else None,
                              format_func=lambda c: t("year.compare_none") if c == NO_COMPARISON else
                              t("year.compare_all") if c == "all" else str(c))
    return None if choice == NO_COMPARISON else choice
