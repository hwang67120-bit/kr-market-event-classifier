from datetime import date, datetime, timedelta, timezone

import pytest

from kmec.store.clock import KST, kst_day, kst_day_start, utc_stamp


def test_stamp_is_in_utc():
    seoul = timezone(timedelta(hours=9))
    assert utc_stamp(datetime(2026, 1, 6, 9, 0, tzinfo=seoul)) == "2026-01-06T00:00:00+00:00"
    assert utc_stamp(datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)) == "2026-01-06T00:00:00+00:00"


@pytest.mark.parametrize("moment", [datetime(2026, 1, 6, 9, 0), "2026-01-06", None])
def test_a_moment_without_a_timezone_is_refused(moment):
    with pytest.raises(ValueError):
        utc_stamp(moment)


def test_the_korean_day_is_nine_hours_ahead_of_utc():
    assert kst_day(datetime(2026, 1, 5, 14, 59, tzinfo=timezone.utc)) == date(2026, 1, 5)
    assert kst_day(datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc)) == date(2026, 1, 6)    # 한국은 자정
    assert kst_day(datetime(2026, 1, 6, 0, 30, tzinfo=KST)) == date(2026, 1, 6)


def test_the_korean_day_starts_at_korean_midnight():
    start = kst_day_start(datetime(2026, 1, 5, 20, 0, tzinfo=timezone.utc))                # 한국 시간 6일 5시
    assert start == datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc)
    assert utc_stamp(start) == "2026-01-05T15:00:00+00:00"
    assert kst_day_start(start) == start                                                   # 0시 정각은 그날에 든다


@pytest.mark.parametrize("function", [kst_day, kst_day_start])
def test_korean_day_needs_a_timezone(function):
    with pytest.raises(ValueError):
        function(datetime(2026, 1, 6, 9, 0))
