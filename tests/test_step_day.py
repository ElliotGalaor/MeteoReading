"""Previous day / next day / latest day on the date page (#133)."""
from datetime import date

from meteo.episodes import step_day

FIRST, LAST = date(1951, 1, 1), date(2026, 12, 15)


def test_steps_move_by_one_day_across_month_and_year():
    assert step_day(date(2003, 8, 31), 1, FIRST, LAST) == date(2003, 9, 1)
    assert step_day(date(2004, 1, 1), -1, FIRST, LAST) == date(2003, 12, 31)


def test_steps_stop_at_both_ends_of_the_data():
    assert step_day(FIRST, -1, FIRST, LAST) == FIRST
    assert step_day(LAST, 1, FIRST, LAST) == LAST
    assert step_day(date(1951, 1, 2), -1, FIRST, LAST) == FIRST


def test_latest_day_jumps_to_the_last_measured_day():
    assert step_day(date(1999, 7, 4), None, FIRST, LAST) == LAST
