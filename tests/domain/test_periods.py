from datetime import date, datetime, timedelta

import pytest

from kmec.domain.periods import InvalidPeriods, Period, Periods, PeriodsNotSet, load_periods

PERIODS = Periods(dev_start=date(2026, 3, 1), eval_start=date(2026, 4, 1))
ONE_DAY = timedelta(days=1)


def write(tmp_path, text):
    path = tmp_path / "split.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("day, expected", [
    (date(2020, 1, 1), Period.TRAIN),                  # 아주 오래된 날
    (PERIODS.dev_start - ONE_DAY, Period.TRAIN),       # 경계 하루 전
    (PERIODS.dev_start, Period.DEV),                   # 경계 날짜는 뒤쪽 기간
    (PERIODS.eval_start - ONE_DAY, Period.DEV),
    (PERIODS.eval_start, Period.EVAL),
    (date(2030, 1, 1), Period.EVAL),                   # 먼 뒷날
])
def test_boundaries(day, expected):
    assert PERIODS.period_of(day) == expected


def test_every_day_falls_in_exactly_one_period_and_never_goes_back():
    """하루씩 넘기며 본다. 기간은 학습 -> 개발 -> 평가 순서로만 바뀐다."""
    order = [Period.TRAIN, Period.DEV, Period.EVAL]
    day = PERIODS.dev_start - 40 * ONE_DAY
    seen = []
    while day < PERIODS.eval_start + 40 * ONE_DAY:
        seen.append(order.index(PERIODS.period_of(day)))
        day += ONE_DAY
    assert seen == sorted(seen)
    assert set(seen) == {0, 1, 2}


def test_period_values_are_plain_words():
    assert [p.value for p in Period] == ["train", "dev", "eval"]


@pytest.mark.parametrize("dev_start, eval_start", [
    (date(2026, 4, 1), date(2026, 4, 1)),      # 같은 날: 개발 기간이 0일
    (date(2026, 4, 2), date(2026, 4, 1)),      # 순서가 거꾸로
    ("2026-03-01", date(2026, 4, 1)),          # 글자로 된 날짜
    (date(2026, 3, 1), datetime(2026, 4, 1)),  # 시각이 붙은 날짜
])
def test_invalid_boundaries_are_rejected(dev_start, eval_start):
    with pytest.raises(InvalidPeriods):
        Periods(dev_start, eval_start)


@pytest.mark.parametrize("bad", ["2026-03-15", datetime(2026, 3, 15, 9), None])
def test_period_of_takes_only_dates(bad):
    with pytest.raises(InvalidPeriods):
        PERIODS.period_of(bad)


def test_load_reads_both_dates(tmp_path):
    loaded = load_periods(write(tmp_path, "dev_start = 2026-03-01\neval_start = 2026-04-01\n"))
    assert loaded == PERIODS


def test_load_says_not_set_when_only_comments(tmp_path):
    with pytest.raises(PeriodsNotSet):
        load_periods(write(tmp_path, "# dev_start = 2026-03-01\n# eval_start = 2026-04-01\n"))


@pytest.mark.parametrize("text", [
    "dev_start = 2026-03-01\n",                                   # 하나만 있음
    "eval_start = 2026-04-01\n",
    'dev_start = "2026-03-01"\neval_start = "2026-04-01"\n',      # 따옴표가 붙음
    "dev_start = 2026-03-01\neval_start = 2026-04-01\nx = 1\n",   # 모르는 항목
])
def test_malformed_files_are_rejected(tmp_path, text):
    with pytest.raises(InvalidPeriods):
        load_periods(write(tmp_path, text))
