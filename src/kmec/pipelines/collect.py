"""바깥에서 자료를 받아 원본 파일에 덧붙인다.

    python -m kmec.pipelines.collect dart --from 2026-01-02 --to 2026-01-02
    python -m kmec.pipelines.collect news --from 2026-01-02 --to 2026-01-02

dart는 DART 공시 목록을 받는다. news는 configs/stocks.toml 의 종목마다 네이버 뉴스 제목을 받는다.
저장소 폴더에서 실행한다. python 은 실행 환경(.venv)의 파이썬이다 (README 의 "바로 해 보기").
인증키는 환경 변수나 저장소 폴더의 .env 파일에서 읽는다
(DART_API_KEY, NAVER_CLIENT_ID, NAVER_CLIENT_SECRET).

중간에 실패해도 그때까지 받은 것은 원본 파일에 남는다. 같은 기간으로 다시 돌리면
이미 받은 것은 건너뛴다(다시 묻기는 하지만 파일에 두 번 쓰지 않는다).

뉴스는 무료 한도 안에서만 받는다. 실행 한 번과 하루(한국 날짜)에 보낼 수 있는 요청 수를
configs/base.toml 의 [naver] 에 정해 두고, 그 수에 닿으면 요청을 보내지 않고 멈춘다.
"""
import argparse
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone

from kmec.collect.dart import DartClient, FilingListSource
from kmec.collect.http import RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.news import NaverNewsClient, NewsItem, NewsSource
from kmec.domain.settings import Settings, find_config_dir, load_settings, secret
from kmec.domain.stocks import Stock, load_stocks
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.clock import kst_day_start
from kmec.store.db import connect
from kmec.store.raw_files import append_raw
from kmec.store.runs import current_commit, record_run, runs_started_since

DART_KEY_NAME = "DART_API_KEY"   # 인증키를 찾을 환경 변수 이름
NAVER_ID_NAME = "NAVER_CLIENT_ID"
NAVER_SECRET_NAME = "NAVER_CLIENT_SECRET"

NEWS_SOURCE = "news"
NEWS_RUN_KIND = "collect_news"


class RequestBudgetExceeded(RuntimeError):
    """이번 실행에 허락된 요청 수를 다 썼다."""


def days_between(first: date, last: date) -> list[date]:
    """first부터 last까지, 양 끝을 포함한 날짜들."""
    if first > last:
        raise ValueError(f"시작일({first})이 종료일({last})보다 뒤입니다")
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ── DART 공시 ─────────────────────────────────────────────────────────────────

def collect_dart(settings: Settings, conn: sqlite3.Connection, client: FilingListSource,
                 first: date, last: date, *,
                 now: Callable[[], datetime] = _utc_now) -> dict:
    """기간의 공시 목록을 하루씩, 시장별로 받아 원본 파일에 덧붙인다. 건수 요약을 돌려준다."""
    days = days_between(first, last)
    budget = settings.dart.max_requests_per_run
    config = {
        "first": first.isoformat(), "last": last.isoformat(),
        "corp_classes": list(settings.dart.corp_classes),
        "page_count": settings.dart.page_count,
        "max_requests": budget,
    }
    with record_run(conn, "collect_dart", code_commit=current_commit(settings.repo_dir),
                    config=config, clock=now) as run:
        counts = run.counts
        counts.update(days_done=0, requests=0, received=0, added=0, skipped=0)
        for day in days:
            for corp_cls in settings.dart.corp_classes:
                # 하루 치가 몇 쪽인지는 받아 봐야 알므로, 한 시장을 받기 전에만 확인한다.
                if client.requests_made >= budget:
                    raise RequestBudgetExceeded(
                        f"요청 {client.requests_made}번으로 이번 실행의 한도({budget})에 닿았습니다. "
                        f"{day}부터 다시 돌리세요."
                    )
                try:
                    result = client.fetch_day(day, corp_cls)
                finally:
                    counts["requests"] = client.requests_made
                appended = append_raw(
                    settings.raw_dir, "dart", day,
                    [(item["rcept_no"], item) for item in result.items],
                    fetched_at=now(),
                )
                counts["received"] += len(result.items)
                counts["added"] += appended.added
                counts["skipped"] += appended.skipped
            counts["days_done"] += 1
            counts["last_day_done"] = day.isoformat()
        return dict(counts)


def make_dart_client(settings: Settings, budget: RequestBudget | None = None) -> DartClient:
    """설정과 인증키로 DART 수집기를 만든다. 인증키가 없으면 MissingSecret. budget은 요청 수 상한이다."""
    api_key = secret(DART_KEY_NAME, env_file=settings.env_file)
    return DartClient(
        api_key,
        throttle=Throttle(settings.dart.min_interval_seconds),
        page_count=settings.dart.page_count,
        timeout=settings.dart.timeout_seconds,
        attempts=settings.dart.attempts,
        budget=budget,
    )


# ── 네이버 뉴스 ───────────────────────────────────────────────────────────────

def news_requests_used_today(conn: sqlite3.Connection, now: datetime) -> int:
    """오늘(한국 날짜) 뉴스 수집이 이미 보낸 요청 수.

    끝을 기록하지 못한 실행(프로그램이 죽은 경우)은 몇 번 보냈는지 알 수 없다.
    그런 실행은 허락됐던 요청 수를 다 쓴 것으로 센다. 적게 세어 한도를 넘는 것보다 낫다.
    """
    used = 0
    for run in runs_started_since(conn, NEWS_RUN_KIND, kst_day_start(now)):
        ended = run["status"] != "running"
        used += run["counts"].get("requests", 0) if ended else run["config"]["request_limit"]
    return used


def news_requests_left(settings: Settings, conn: sqlite3.Connection, now: datetime) -> int:
    """이번 실행이 보낼 수 있는 요청 수. 실행 한 번의 상한과 오늘 남은 수 가운데 작은 쪽."""
    left_today = settings.naver.max_requests_per_day - news_requests_used_today(conn, now)
    return max(0, min(settings.naver.max_requests_per_run, left_today))


def news_record(stock: Stock, item: NewsItem) -> tuple[str, dict]:
    """원본 파일에 쓸 (키, 내용). 같은 기사가 두 종목에 걸리면 종목마다 한 줄씩 남는다."""
    return f"{stock.code}:{item.link}", {
        "stock_code": stock.code, "corp_name": stock.name, "query": stock.query,
        "title": item.title, "link": item.link, "originallink": item.original_link,
        "published_at": item.published_at.isoformat(),
    }


def _store_news(settings: Settings, stock: Stock, items: Sequence[NewsItem],
                fetched_at: datetime) -> tuple[int, int]:
    """기사를 나온 날(한국 날짜)별 원본 파일에 덧붙인다. (새로 쓴 건수, 이미 있던 건수)를 돌려준다."""
    records_by_day: dict[date, list[tuple[str, dict]]] = defaultdict(list)
    for item in items:
        records_by_day[item.published_day].append(news_record(stock, item))
    added = skipped = 0
    for day, records in sorted(records_by_day.items()):
        appended = append_raw(settings.raw_dir, NEWS_SOURCE, day, records, fetched_at=fetched_at)
        added += appended.added
        skipped += appended.skipped
    return added, skipped


def _collect_stock_news(settings: Settings, client: NewsSource, stock: Stock,
                        first: date, last: date, counts: dict, now: Callable[[], datetime]) -> None:
    """한 종목의 기사를 받아 저장하고 건수를 더한다."""
    try:
        result = client.fetch_since(stock.query, first, settings.naver.max_pages_per_stock)
    finally:
        counts["requests"] = client.requests_made
    in_period = [item for item in result.items if item.published_day <= last]
    added, skipped = _store_news(settings, stock, in_period, now())
    counts["received"] += len(result.items)
    counts["in_period"] += len(in_period)
    counts["added"] += added
    counts["skipped"] += skipped
    if not result.reached_oldest_day:
        counts["cut_short"].append(stock.code)   # 첫날까지 다 받지 못한 종목


def collect_news(settings: Settings, conn: sqlite3.Connection, client: NewsSource,
                 stocks: Sequence[Stock], first: date, last: date, *,
                 now: Callable[[], datetime] = _utc_now) -> dict:
    """종목마다 기사 제목을 새것부터 받아, 나온 날이 기간 안인 것을 원본 파일에 덧붙인다."""
    if first > last:
        raise ValueError(f"시작일({first})이 종료일({last})보다 뒤입니다")
    config = {
        "first": first.isoformat(), "last": last.isoformat(),
        "stocks": [stock.code for stock in stocks],
        "page_size": settings.naver.page_size,
        "max_pages_per_stock": settings.naver.max_pages_per_stock,
        "request_limit": client.request_limit,
    }
    with record_run(conn, NEWS_RUN_KIND, code_commit=current_commit(settings.repo_dir),
                    config=config, clock=now) as run:
        counts = run.counts
        counts.update(stocks_done=0, requests=0, received=0, in_period=0, added=0, skipped=0,
                      cut_short=[])
        for stock in stocks:
            _collect_stock_news(settings, client, stock, first, last, counts, now)
            counts["stocks_done"] += 1
            counts["last_stock_done"] = stock.code
        return dict(counts)


def make_news_client(settings: Settings, request_limit: int) -> NaverNewsClient:
    """설정과 인증 정보로 뉴스 수집기를 만든다. 요청을 request_limit번까지만 보낸다."""
    return NaverNewsClient(
        secret(NAVER_ID_NAME, env_file=settings.env_file),
        secret(NAVER_SECRET_NAME, env_file=settings.env_file),
        throttle=Throttle(settings.naver.min_interval_seconds),
        budget=RequestBudget(request_limit),
        page_size=settings.naver.page_size,
        timeout=settings.naver.timeout_seconds,
        attempts=settings.naver.attempts,
    )


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _in_one_line(counts: dict) -> str:
    return ", ".join(f"{name}={value}" for name, value in counts.items())


def _run_dart(settings: Settings, conn: sqlite3.Connection, first: date, last: date) -> int:
    counts = collect_dart(settings, conn, make_dart_client(settings), first, last)
    print(f"DART {first} ~ {last}: " + _in_one_line(counts))
    return 0


def _run_news(settings: Settings, conn: sqlite3.Connection, first: date, last: date) -> int:
    stocks = load_stocks(settings.stocks_file)
    request_limit = news_requests_left(settings, conn, _utc_now())
    if request_limit == 0:
        print(f"[뉴스] 멈춤: 오늘 보낼 수 있는 요청 수({settings.naver.max_requests_per_day})를 "
              "다 썼습니다. 내일(한국 날짜) 다시 돌리세요.")
        return 1
    client = make_news_client(settings, request_limit)
    try:
        counts = collect_news(settings, conn, client, stocks, first, last)
    except RequestBudgetSpent as error:
        print(f"[뉴스] 멈춤: {error}. 그전에 받은 것은 저장되어 있습니다. "
              "상한은 configs/base.toml 의 [naver] 에 있습니다.")
        return 1
    print(f"네이버 뉴스 {first} ~ {last}: " + _in_one_line(counts))
    return 0


_RUNNERS = {"dart": _run_dart, NEWS_SOURCE: _run_news}


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.collect",
                                     description="바깥에서 자료를 받아 원본 파일에 덧붙입니다.")
    parser.add_argument("source", choices=sorted(_RUNNERS), help="받을 곳")
    parser.add_argument("--from", dest="first", type=date.fromisoformat, required=True,
                        help="시작일 (YYYY-MM-DD. 공시는 접수일, 뉴스는 기사가 나온 날)")
    parser.add_argument("--to", dest="last", type=date.fromisoformat, required=True,
                        help="종료일 (YYYY-MM-DD, 이날 포함)")
    args = parser.parse_args(argv)

    settings = load_settings(find_config_dir())
    conn = connect(settings.db_file)
    try:
        return _RUNNERS[args.source](settings, conn, args.first, args.last)
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
