"""지수의 하루 값과, 그 값들로 하는 계산 (docs/design.md 28번).

지수: 여러 종목의 값을 묶어 하나의 숫자로 나타낸 것. 코스피, 코스닥이 지수다.

- 계산은 모두 여기서 코드가 한다. 모델에게 숫자를 견주게 하지 않는다 (27번의 가드레일 8).
- 지난 값끼리만 견준다. 앞으로 오를지 내릴지는 말하지 않는다 (가드레일 9).
- 견줄 날의 값이 받은 자료에 없으면 그 줄을 만들지 않고, 없다고 알린다 (가드레일 10).
"""
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

PREVIOUS_DAY, WEEK_AGO, MONTH_AGO, YEAR_AGO = "전 거래일", "한 주 전", "한 달 전", "1년 전"

# 견줄 날이 쉬는 날이면 그 앞의 가장 가까운 거래일과 견준다. 이보다 멀리 떨어진 날과는 견주지 않는다.
# 설과 추석 연휴가 주말과 붙어도 열흘을 넘지 않는다. 1년 범위가 1년 전까지 닿았는지도 이 날 수로 본다.
MAX_DAYS_BEFORE_THE_ASKED_DAY = 10

_CENT = Decimal("0.01")


class InvalidIndexDays(ValueError):
    """지수의 하루 값이 계산할 수 없는 모양이다."""


@dataclass(frozen=True, slots=True)
class IndexDay:
    """지수의 하루 값. 정규 시장이 끝났을 때의 값이다."""
    name: str
    day: date
    close: Decimal          # 종가: 그날의 마지막 값
    opening: Decimal        # 시가: 그날의 첫 값
    high: Decimal           # 고가: 그날 가장 높았던 값
    low: Decimal            # 저가: 그날 가장 낮았던 값
    volume: int             # 거래량. 자료가 준 수 그대로다 (단위는 확인하지 못했다)
    traded_value: int       # 거래대금. 자료가 준 수 그대로다 (단위는 확인하지 못했다)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise InvalidIndexDays("지수 이름이 비어 있습니다")
        for label, value in (("종가", self.close), ("시가", self.opening), ("고가", self.high), ("저가", self.low)):
            if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
                raise InvalidIndexDays(f"{self.name} {self.day}의 {label}가 0보다 큰 수가 아닙니다: {value!r}")
        if not self.low <= self.close <= self.high or not self.low <= self.opening <= self.high:
            raise InvalidIndexDays(
                f"{self.name} {self.day}의 값이 저가와 고가 사이에 있지 않습니다: "
                f"저가 {self.low}, 시가 {self.opening}, 종가 {self.close}, 고가 {self.high}")
        if self.volume < 0 or self.traded_value < 0:
            raise InvalidIndexDays(f"{self.name} {self.day}의 거래량이나 거래대금이 0보다 작습니다")


@dataclass(frozen=True, slots=True)
class Comparison:
    """가장 새 날의 종가를 지난 어느 날의 종가와 견준 것."""
    label: str               # "전 거래일", "한 주 전", "한 달 전", "1년 전"
    since: IndexDay          # 견준 날
    difference: Decimal      # 새 종가 - 옛 종가
    rate_percent: Decimal    # 옛 종가에 견준 비율(%). 소수 둘째 자리까지


@dataclass(frozen=True, slots=True)
class YearRange:
    """가장 새 날까지 1년 동안의 가장 낮은 값과 가장 높은 값 (하루 중의 저가와 고가로 본다)."""
    first_day: date                   # 범위를 잰 첫 거래일
    is_whole_year: bool               # 받은 자료가 1년 전까지 닿았는가. 아니면 범위는 받은 만큼만 잰 것이다
    low: Decimal
    low_day: date
    high: Decimal
    high_day: date
    position_percent: int | None      # 가장 새 종가의 자리. 최저가 0, 최고가 100. 최저와 최고가 같으면 없다


@dataclass(frozen=True, slots=True)
class IndexSummary:
    latest: IndexDay                        # 받은 것 가운데 가장 새 날
    comparisons: tuple[Comparison, ...]     # 견줄 날의 값이 있는 것만
    not_compared: tuple[str, ...]           # 견줄 날의 값이 받은 자료에 없어 견주지 못한 것
    year_range: YearRange


def summarize_index(days: Sequence[IndexDay]) -> IndexSummary:
    """한 지수의 하루 값들로, 가장 새 날을 지난 날들과 견주고 1년 범위를 잰다. 받은 차례는 따지지 않는다."""
    if not days:
        raise InvalidIndexDays("지수의 하루 값이 하나도 없습니다")
    if len({day.name for day in days}) != 1:
        raise InvalidIndexDays(f"여러 지수가 섞여 있습니다: {sorted({day.name for day in days})}")
    if len({day.day for day in days}) != len(days):
        raise InvalidIndexDays(f"{days[0].name}: 같은 날의 값이 둘 이상입니다")
    by_day = sorted(days, key=lambda day: day.day)
    latest = by_day[-1]
    year_ago = _same_day_a_year_before(latest.day)
    asked = ((PREVIOUS_DAY, latest.day - timedelta(days=1)), (WEEK_AGO, latest.day - timedelta(days=7)),
             (MONTH_AGO, _same_day_a_month_before(latest.day)), (YEAR_AGO, year_ago))
    comparisons, not_compared = [], []
    for label, asked_day in asked:
        since = _last_day_on_or_before(by_day, asked_day)
        if since is None:
            not_compared.append(label)
        else:
            comparisons.append(_compared(label, latest, since))
    return IndexSummary(latest, tuple(comparisons), tuple(not_compared),
                        _year_range(latest, [day for day in by_day if day.day > year_ago], year_ago))


def _compared(label: str, latest: IndexDay, since: IndexDay) -> Comparison:
    difference = latest.close - since.close
    rate = (difference / since.close * 100).quantize(_CENT, rounding=ROUND_HALF_UP)
    return Comparison(label, since, difference, rate)


def _last_day_on_or_before(by_day: Sequence[IndexDay], asked_day: date) -> IndexDay | None:
    """asked_day나 그 앞의 가장 가까운 거래일. 너무 멀리 떨어져 있으면 없는 것으로 본다."""
    earliest_allowed = asked_day - timedelta(days=MAX_DAYS_BEFORE_THE_ASKED_DAY)
    for day in reversed(by_day):
        if day.day <= asked_day:
            return day if day.day >= earliest_allowed else None
    return None


def _year_range(latest: IndexDay, last_year: Sequence[IndexDay], year_ago: date) -> YearRange:
    lowest = min(last_year, key=lambda day: (day.low, day.day))            # 같은 값이면 먼저 온 날
    highest = max(last_year, key=lambda day: (day.high, -day.day.toordinal()))
    position = None
    if highest.high > lowest.low:
        share = (latest.close - lowest.low) / (highest.high - lowest.low) * 100
        position = int(share.quantize(Decimal(1), rounding=ROUND_HALF_UP))
    first_day = last_year[0].day
    is_whole_year = first_day <= year_ago + timedelta(days=MAX_DAYS_BEFORE_THE_ASKED_DAY + 1)
    return YearRange(first_day, is_whole_year, lowest.low, lowest.day, highest.high, highest.day, position)


def _same_day_a_month_before(day: date) -> date:
    """한 달 전의 같은 날. 그 달에 그 날이 없으면(3월 31일 → 2월) 그 달의 마지막 날."""
    year, month = (day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12)
    return _day_or_month_end(year, month, day.day)


def _same_day_a_year_before(day: date) -> date:
    """1년 전의 같은 날. 2월 29일은 2월 28일로 본다."""
    return _day_or_month_end(day.year - 1, day.month, day.day)


def _day_or_month_end(year: int, month: int, day_of_month: int) -> date:
    first_of_next = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    month_end = first_of_next - timedelta(days=1)
    return date(year, month, min(day_of_month, month_end.day))
