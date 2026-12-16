from datetime import datetime, timedelta, timezone

import pytest

from kmec.store.clock import utc_stamp


def test_stamp_is_in_utc():
    seoul = timezone(timedelta(hours=9))
    assert utc_stamp(datetime(2026, 1, 6, 9, 0, tzinfo=seoul)) == "2026-01-06T00:00:00+00:00"
    assert utc_stamp(datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)) == "2026-01-06T00:00:00+00:00"


@pytest.mark.parametrize("moment", [datetime(2026, 1, 6, 9, 0), "2026-01-06", None])
def test_a_moment_without_a_timezone_is_refused(moment):
    with pytest.raises(ValueError):
        utc_stamp(moment)
