"""지수의 하루 값으로 하는 계산. 아래 값은 모두 지어낸 것이다."""
from datetime import date
from decimal import Decimal

import pytest
from fake_market_index import index_day, weekdays

from kmec.domain.market_index import (
    MONTH_AGO,
    PREVIOUS_DAY,
    WEEK_AGO,
    YEAR_AGO,
    IndexDay,
    InvalidIndexDays,
    summarize_index,
)

KOSPI = "코스피"


def day(month_day: str, close: str, year: int = 2026, **more) -> IndexDay:
    month, day_of_month = month_day.split("-")
    return index_day(KOSPI, date(year, int(month), int(day_of_month)), close, **more)


def compared(summary, label):
    found = [comparison for comparison in summary.comparisons if comparison.label == label]
    assert len(found) == 1
    return found[0]


# ── 하루 값 ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("close, opening, high, low", [
    ("0", "10", "10", "10"), ("-1", "10", "10", "10"), ("NaN", "10", "10", "10"), ("Infinity", "10", "10", "10"),
    ("10", "0", "10", "10"), ("10", "10", "0", "10"), ("10", "10", "10", "0"),
    ("11", "10", "10", "9"),          # 종가가 고가보다 높다
    ("8", "10", "10", "9"),           # 종가가 저가보다 낮다
    ("10", "11", "10", "9"),          # 시가가 고가보다 높다
    ("10", "8", "10", "9"),           # 시가가 저가보다 낮다
])
def test_a_day_with_values_that_cannot_be_is_refused(close, opening, high, low):
    with pytest.raises(InvalidIndexDays):
        IndexDay(KOSPI, date(2026, 12, 23), Decimal(close), Decimal(opening), Decimal(high), Decimal(low), 1, 1)


def test_a_day_at_the_edges_of_its_range_is_accepted():
    IndexDay(KOSPI, date(2026, 12, 23), Decimal("9"), Decimal("10"), Decimal("10"), Decimal("9"), 0, 0)


@pytest.mark.parametrize("name, volume, traded_value", [("", 1, 1), ("  ", 1, 1), (KOSPI, -1, 1), (KOSPI, 1, -1)])
def test_a_day_without_a_name_or_with_negative_amounts_is_refused(name, volume, traded_value):
    with pytest.raises(InvalidIndexDays):
        IndexDay(name, date(2026, 12, 23), Decimal(10), Decimal(10), Decimal(10), Decimal(10), volume, traded_value)


def test_a_value_that_is_not_a_decimal_is_refused():
    with pytest.raises(InvalidIndexDays):
        IndexDay(KOSPI, date(2026, 12, 23), 10.5, Decimal(10), Decimal(11), Decimal(10), 1, 1)


# ── 견주기 ────────────────────────────────────────────────────────────────────

def test_the_newest_day_is_compared_with_the_trading_day_before_it():
    summary = summarize_index([day("12-23", "5223.44"), day("12-22", "5200.45"), day("12-21", "5100.00")])
    previous = compared(summary, PREVIOUS_DAY)
    assert summary.latest.day == date(2026, 12, 23)
    assert (previous.since.day, previous.difference, previous.rate_percent) == (
        date(2026, 12, 22), Decimal("22.99"), Decimal("0.44"))


def test_the_order_the_days_came_in_does_not_matter():
    days = [day("12-21", "5100.00"), day("12-23", "5223.44"), day("12-22", "5200.45")]
    assert summarize_index(days) == summarize_index(sorted(days, key=lambda one: one.day))
    assert summarize_index(days).latest.close == Decimal("5223.44")


def test_a_fall_has_a_minus_sign_and_the_rate_is_against_the_older_close():
    summary = summarize_index([day("12-22", "200.00"), day("12-23", "150.00")])
    previous = compared(summary, PREVIOUS_DAY)
    assert (previous.difference, previous.rate_percent) == (Decimal("-50.00"), Decimal("-25.00"))


@pytest.mark.parametrize("older, newer, rate", [
    ("1000.00", "1001.25", "0.13"),      # 0.125 → 0.13 (반올림)
    ("1000.00", "1001.24", "0.12"),
    ("1000.00", "998.75", "-0.13"),      # -0.125 → -0.13
    ("3.00", "4.00", "33.33"),
])
def test_the_rate_is_rounded_to_two_places(older, newer, rate):
    summary = summarize_index([day("12-22", older), day("12-23", newer)])
    assert compared(summary, PREVIOUS_DAY).rate_percent == Decimal(rate)


def test_a_week_a_month_and_a_year_ago_are_found_by_the_calendar():
    days = weekdays(KOSPI, date(2025, 12, 1), date(2026, 12, 23))
    summary = summarize_index(days)
    assert [(one.label, one.since.day) for one in summary.comparisons] == [
        (PREVIOUS_DAY, date(2026, 12, 22)), (WEEK_AGO, date(2026, 12, 16)),
        (MONTH_AGO, date(2026, 11, 23)), (YEAR_AGO, date(2025, 12, 23))]
    assert summary.not_compared == ()


def test_when_the_asked_day_was_a_holiday_the_trading_day_before_it_is_used():
    """12월 16일이 쉬는 날이면 한 주 전은 12월 15일이다. 12월 17일(그 뒤의 날)은 쓰지 않는다."""
    days = [day("12-15", "100.00"), day("12-17", "300.00"), day("12-22", "110.00"), day("12-23", "120.00")]
    week = compared(summarize_index(days), WEEK_AGO)
    assert (week.since.day, week.difference, week.rate_percent) == (
        date(2026, 12, 15), Decimal("20.00"), Decimal("20.00"))


def test_a_day_too_far_before_the_asked_day_is_not_used():
    """한 주 전(12월 16일)의 열흘 앞은 12월 6일이다. 그날까지는 쓰고, 그보다 앞은 쓰지 않는다."""
    near = summarize_index([day("12-06", "100.00"), day("12-23", "120.00")])
    far = summarize_index([day("12-05", "100.00"), day("12-23", "120.00")])
    assert compared(near, WEEK_AGO).since.day == date(2026, 12, 6)
    assert WEEK_AGO in far.not_compared and all(one.label != WEEK_AGO for one in far.comparisons)


def test_what_cannot_be_compared_is_named_and_not_made_up():
    summary = summarize_index([day("12-22", "100.00"), day("12-23", "120.00")])
    assert [one.label for one in summary.comparisons] == [PREVIOUS_DAY]
    assert summary.not_compared == (WEEK_AGO, MONTH_AGO, YEAR_AGO)


def test_one_day_alone_is_compared_with_nothing():
    summary = summarize_index([day("12-23", "120.00")])
    assert summary.comparisons == () and summary.not_compared == (PREVIOUS_DAY, WEEK_AGO, MONTH_AGO, YEAR_AGO)


@pytest.mark.parametrize("latest, month_ago, year_ago", [
    (date(2026, 3, 31), date(2026, 2, 28), date(2025, 3, 31)),      # 2월에는 31일이 없다
    (date(2026, 1, 15), date(2025, 12, 15), date(2025, 1, 15)),     # 1월의 한 달 전은 지난해 12월
    (date(2028, 2, 29), date(2028, 1, 29), date(2027, 2, 28)),      # 2월 29일의 1년 전은 2월 28일
    (date(2026, 12, 31), date(2026, 11, 30), date(2025, 12, 31)),
])
def test_a_month_and_a_year_before_keep_the_day_or_take_the_month_end(latest, month_ago, year_ago):
    days = [index_day(KOSPI, one, "100.00") for one in (latest, month_ago, year_ago)]
    summary = summarize_index(days)
    assert compared(summary, MONTH_AGO).since.day == month_ago
    assert compared(summary, YEAR_AGO).since.day == year_ago


def test_a_month_ago_is_the_same_day_of_the_month_before_and_not_thirty_days_ago():
    """3월 15일의 한 달 전은 2월 15일이다. 30일 전(2월 13일)이 아니다."""
    days = [day("02-13", "100.00"), day("02-15", "200.00"), day("03-15", "220.00")]
    month = compared(summarize_index(days), MONTH_AGO)
    assert (month.since.day, month.rate_percent) == (date(2026, 2, 15), Decimal("10.00"))


def test_a_year_ago_is_the_same_day_of_the_year_before_and_not_365_days_ago():
    """윤년인 2028년 12월 23일의 1년 전은 2027년 12월 23일이다. 365일 전(12월 24일)이 아니다."""
    days = [day("12-23", "100.00", year=2027), day("12-24", "200.00", year=2027), day("12-23", "150.00", year=2028)]
    year = compared(summarize_index(days), YEAR_AGO)
    assert (year.since.day, year.rate_percent) == (date(2027, 12, 23), Decimal("50.00"))
    assert summarize_index(days).year_range.first_day == date(2027, 12, 24)


# ── 최근 1년 범위 ─────────────────────────────────────────────────────────────

def test_the_year_range_uses_the_lows_and_highs_within_the_days():
    days = [day("12-21", "100.00", low="80.00", high="105.00"),
            day("12-22", "110.00", low="95.00", high="130.00"),
            day("12-23", "120.00", low="115.00", high="125.00")]
    year = summarize_index(days).year_range
    assert (year.low, year.low_day, year.high, year.high_day) == (
        Decimal("80.00"), date(2026, 12, 21), Decimal("130.00"), date(2026, 12, 22))
    assert year.position_percent == 80          # (120 - 80) / (130 - 80)
    assert year.first_day == date(2026, 12, 21)


def test_the_lowest_low_and_the_highest_high_need_not_be_on_the_days_of_the_lowest_and_highest_close():
    """종가가 가장 낮은 날(12월 21일)과 저가가 가장 낮은 날(12월 22일)이 다르다. 고가도 그렇다."""
    days = [day("12-21", "100.00", low="95.00", high="150.00"),
            day("12-22", "110.00", low="80.00", high="115.00"),
            day("12-23", "120.00", low="118.00", high="125.00")]
    year = summarize_index(days).year_range
    assert (year.low, year.low_day, year.high, year.high_day) == (
        Decimal("80.00"), date(2026, 12, 22), Decimal("150.00"), date(2026, 12, 21))


def test_the_year_range_leaves_out_the_same_day_a_year_ago_and_everything_before_it():
    days = [day("12-22", "900.00", year=2025, low="1.00", high="9000.00"),     # 1년 전의 같은 날보다 앞
            day("12-23", "900.00", year=2025, low="2.00", high="8000.00"),     # 1년 전의 같은 날: 넣지 않는다
            day("12-24", "100.00", year=2025, low="90.00", high="100.00"),
            day("12-23", "120.00", low="110.00", high="140.00")]
    year = summarize_index(days).year_range
    assert (year.first_day, year.low, year.high) == (date(2025, 12, 24), Decimal("90.00"), Decimal("140.00"))
    assert year.is_whole_year is True


@pytest.mark.parametrize("first_day, whole", [(date(2026, 1, 3), True), (date(2026, 1, 4), False)])
def test_a_range_that_starts_late_says_it_is_not_a_whole_year(first_day, whole):
    """1년 전(2025-12-23)의 열하루 뒤(2026-01-03)까지 시작했으면 1년으로 본다."""
    days = [index_day(KOSPI, first_day, "100.00"), day("12-23", "120.00")]
    assert summarize_index(days).year_range.is_whole_year is whole


def test_of_days_with_the_same_low_or_high_the_first_is_named():
    days = [day("12-21", "100.00", low="90.00", high="130.00"), day("12-22", "100.00", low="90.00", high="130.00"),
            day("12-23", "100.00", low="95.00", high="120.00")]
    year = summarize_index(days).year_range
    assert (year.low_day, year.high_day) == (date(2026, 12, 21), date(2026, 12, 21))


@pytest.mark.parametrize("close, position", [("80.00", 0), ("130.00", 100), ("105.00", 50), ("80.25", 1), ("80.24", 0)])
def test_the_position_runs_from_the_low_to_the_high_and_is_rounded(close, position):
    days = [day("12-22", "100.00", low="80.00", high="130.00"), day("12-23", close, low="80.00", high="130.00")]
    assert summarize_index(days).year_range.position_percent == position


def test_a_range_that_is_one_point_has_no_position():
    assert summarize_index([day("12-23", "100.00")]).year_range.position_percent is None


# ── 계산할 수 없는 것 ────────────────────────────────────────────────────────

def test_no_days_two_indexes_or_one_day_twice_are_refused():
    with pytest.raises(InvalidIndexDays, match="하나도 없습니다"):
        summarize_index([])
    with pytest.raises(InvalidIndexDays, match="섞여"):
        summarize_index([day("12-23", "1.00"), index_day("코스닥", date(2026, 12, 22), "1.00")])
    with pytest.raises(InvalidIndexDays, match="같은 날"):
        summarize_index([day("12-23", "1.00"), day("12-23", "2.00")])
