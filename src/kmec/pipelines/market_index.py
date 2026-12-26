"""지수 보기: 지수(코스피, 코스닥)의 하루 값을 물을 때 받아, 지난 날들과 견준 숫자를 보여 준다 (docs/design.md 28번).

    python -m kmec.pipelines.market_index                          # 설정에 적힌 지수 모두
    python -m kmec.pipelines.market_index 코스피
    python -m kmec.pipelines.market_index --today 2026-12-24 코스닥  # 그날까지의 값으로 보기

저장소 폴더에서 실행한다. 인증키는 환경 변수나 저장소 폴더의 .env 파일에서 읽는다 (DATA_GO_KR_SERVICE_KEY).

- 지수 하나에 요청 한 번이다. 1년 남짓의 하루 값을 받아, 가장 새 날을 전 거래일, 한 주 전, 한 달 전, 1년 전과 견주고
  최근 1년의 최저와 최고를 잰다. 계산은 코드가 한다 (kmec.domain.market_index).
- 받은 값은 저장하지 않는다. DB는 읽지도 쓰지도 않는다.
- 실시간이 아니다. 자료는 하루 한 번 바뀌고, 그날 값은 다음 영업일 오후 1시 뒤에 나온다.
- 지난 값끼리만 견준다. 앞으로 오를지 내릴지는 말하지 않는다.

끝나는 값: 0 = 모두 보여 줌, 2 = 하나라도 보여 주지 못함.
"""
import argparse
import sys
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Protocol

from kmec.collect.http import HttpError, RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.market_index import (
    SOURCE_NAME,
    MarketIndexClient,
    MarketIndexError,
    MarketIndexKeyRefused,
    MarketIndexLimitExceeded,
)
from kmec.domain.market_index import IndexDay, IndexSummary, InvalidIndexDays, summarize_index
from kmec.domain.settings import InvalidSettings, MissingSecret, Settings, find_config_dir, load_settings, secret
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.clock import kst_day

TAG = "[지수]"
SHOWN, NOT_SHOWN = 0, 2
KEY_NAME = "DATA_GO_KR_SERVICE_KEY"
# 1년 전의 같은 날이 쉬는 날이어도 그 앞의 거래일까지 들어오게, 1년(366일)에 두 주를 더해 받는다.
DAYS_BACK = 380
SOURCE_LINE = (f"출처: {SOURCE_NAME} (한국거래소의 값). 실시간이 아닙니다. "
               "하루 한 번 바뀌고, 그날 값은 다음 영업일 오후 1시 뒤에 나옵니다.")
NO_FORECAST_LINE = "지난 값끼리 견준 것입니다. 앞으로 오를지 내릴지는 말하지 않습니다."


class UnknownIndex(ValueError):
    """설정에 없는 지수 이름이다."""


class NoIndexDays(RuntimeError):
    """그 기간에 받은 값이 하나도 없다."""


class IndexSource(Protocol):
    """지수의 하루 값을 내주는 것."""
    requests_made: int

    def fetch_days(self, name: str, first: date, last: date) -> tuple[IndexDay, ...]: ...


def make_index_client(settings: Settings, budget: RequestBudget | None = None) -> MarketIndexClient:
    """설정과 인증키로 지수 수집기를 만든다. 인증키가 없으면 MissingSecret. budget은 요청 수 상한이다."""
    return MarketIndexClient(
        secret(KEY_NAME, env_file=settings.env_file),
        throttle=Throttle(settings.market_index.min_interval_seconds),
        timeout=settings.market_index.timeout_seconds,
        attempts=settings.market_index.attempts,
        budget=budget,
    )


def look_at_index(source: IndexSource, settings: Settings, name: str, today: date) -> IndexSummary:
    """지수 하나의 값을 today까지 받아 견준다. 받은 값은 저장하지 않는다."""
    if name not in settings.market_index.names:
        raise UnknownIndex(f"볼 수 있는 지수는 {', '.join(settings.market_index.names)}입니다: {name!r}")
    days = source.fetch_days(name, today - timedelta(days=DAYS_BACK), today)
    if not days:
        raise NoIndexDays(f"{name}: {today - timedelta(days=DAYS_BACK)}~{today}에 받은 값이 없습니다")
    return summarize_index(days)


def summary_lines(summary: IndexSummary, today: date) -> list[str]:
    """지수 하나를 견준 것을 사람이 읽을 줄들로 바꾼다. 첫 줄이 가장 새 날의 종가, 둘째 줄이 그날의 나머지 값이다."""
    latest, year = summary.latest, summary.year_range
    head = f"{latest.name}: {latest.day} 종가 {_number(latest.close)}"
    if latest.day != today:
        head += f" (받은 것 가운데 가장 새 날입니다. 오늘은 {today})"
    lines = [head, f"  그날 시가 {_number(latest.opening)}, 고가 {_number(latest.high)}, 저가 {_number(latest.low)}, "
                   f"거래량 {latest.volume:,}, 거래대금 {latest.traded_value:,} (거래량과 거래대금은 자료가 준 수 그대로)"]
    for compared in summary.comparisons:
        lines.append(f"  {compared.label}({compared.since.day}) {_number(compared.since.close)}보다 "
                     f"{_signed(compared.difference)} ({compared.rate_percent:+.2f}%)")
    for label in summary.not_compared:
        lines.append(f"  {label}: 견줄 날의 값이 받은 자료에 없어 견주지 못했습니다")
    span = f"  최근 1년 범위({year.first_day}~{latest.day}): 최저 {_number(year.low)} ({year.low_day}), " \
           f"최고 {_number(year.high)} ({year.high_day})"
    if year.position_percent is not None:
        span += f". 종가는 최저에서 최고까지의 {year.position_percent}% 자리"
    if not year.is_whole_year:
        span += ". 받은 자료가 1년에 못 미쳐 받은 만큼만 쟀습니다"
    lines.append(span)
    return lines


def _number(value: Decimal) -> str:
    return f"{value:,.2f}"


def _signed(value: Decimal) -> str:
    return f"{value:+,.2f}"


def today_in_korea() -> date:
    return kst_day(datetime.now(timezone.utc))


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.market_index",
        description="지수의 하루 값을 받아 지난 날들과 견준 숫자를 보여 줍니다. 받은 값은 저장하지 않습니다.")
    parser.add_argument("names", nargs="*", metavar="지수", help="지수 이름. 적지 않으면 설정에 적힌 지수 모두")
    parser.add_argument("--today", type=date.fromisoformat, default=None, metavar="날짜",
                        help="이 날까지의 값으로 봅니다 (YYYY-MM-DD). 적지 않으면 오늘")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(find_config_dir())
        source = make_index_client(settings, RequestBudget(settings.market_index.max_requests))
    except (InvalidSettings, MissingSecret) as error:
        print(f"{TAG} 실행할 수 없음: {type(error).__name__}: {error}")
        return NOT_SHOWN
    today = args.today or today_in_korea()
    exit_code, shown = SHOWN, 0
    for name in args.names or settings.market_index.names:
        try:
            lines = summary_lines(look_at_index(source, settings, name, today), today)
        except (UnknownIndex, NoIndexDays, InvalidIndexDays, MarketIndexError, HttpError,
                RequestBudgetSpent) as error:
            print(f"{TAG} {name}: 보여 주지 못함: {type(error).__name__}: {error}")
            exit_code = NOT_SHOWN
            if isinstance(error, (MarketIndexKeyRefused, MarketIndexLimitExceeded, RequestBudgetSpent)):
                break       # 다음 지수를 물어도 같은 답이 온다. 요청을 더 쓰지 않는다
            continue
        shown += 1
        for line in lines:
            print(f"{TAG} {line}")
    if shown:
        print(f"{TAG} {SOURCE_LINE}")
        print(f"{TAG} 받은 값은 저장하지 않았습니다. {NO_FORECAST_LINE}")
    print(f"{TAG} 요청 {source.requests_made}번을 썼습니다.")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
