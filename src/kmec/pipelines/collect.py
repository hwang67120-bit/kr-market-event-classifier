"""바깥에서 자료를 받아 원본 파일에 덧붙인다.

    PYTHONPATH=src .venv/bin/python -m kmec.pipelines.collect dart --from 2026-01-02 --to 2026-01-02

지금은 DART 공시 목록만 받는다. 저장소 폴더에서 실행한다.
패키지를 설치하지 않았으므로 PYTHONPATH=src 를 앞에 붙여야 한다.
인증키는 환경 변수 DART_API_KEY 나 저장소 폴더의 .env 파일에서 읽는다.

중간에 실패해도 그때까지 받은 날의 원본은 파일에 남는다. 같은 기간으로 다시 돌리면
이미 받은 것은 건너뛴다(다시 묻기는 하지만 파일에 두 번 쓰지 않는다).
"""
import argparse
import sqlite3
import sys
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone

from kmec.collect.dart import DartClient, FilingListSource
from kmec.collect.http import Throttle
from kmec.domain.settings import Settings, find_config_dir, load_settings, secret
from kmec.store.db import connect
from kmec.store.raw_files import append_raw
from kmec.store.runs import current_commit, record_run

DART_KEY_NAME = "DART_API_KEY"   # 인증키를 찾을 환경 변수 이름


class RequestBudgetExceeded(RuntimeError):
    """이번 실행에 허락된 요청 수를 다 썼다."""


def days_between(first: date, last: date) -> list[date]:
    """first부터 last까지, 양 끝을 포함한 날짜들."""
    if first > last:
        raise ValueError(f"시작일({first})이 종료일({last})보다 뒤입니다")
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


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


def make_dart_client(settings: Settings) -> DartClient:
    """설정과 인증키로 DART 수집기를 만든다. 인증키가 없으면 MissingSecret."""
    api_key = secret(DART_KEY_NAME, env_file=settings.env_file)
    return DartClient(
        api_key,
        throttle=Throttle(settings.dart.min_interval_seconds),
        page_count=settings.dart.page_count,
        timeout=settings.dart.timeout_seconds,
        attempts=settings.dart.attempts,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.collect",
                                     description="바깥에서 자료를 받아 원본 파일에 덧붙입니다.")
    parser.add_argument("source", choices=["dart"], help="받을 곳")
    parser.add_argument("--from", dest="first", type=date.fromisoformat, required=True,
                        help="시작일 (YYYY-MM-DD, 접수일 기준)")
    parser.add_argument("--to", dest="last", type=date.fromisoformat, required=True,
                        help="종료일 (YYYY-MM-DD, 이날 포함)")
    args = parser.parse_args(argv)

    settings = load_settings(find_config_dir())
    client = make_dart_client(settings)
    conn = connect(settings.db_file)
    try:
        counts = collect_dart(settings, conn, client, args.first, args.last)
    finally:
        conn.close()
    print(f"DART {args.first} ~ {args.last}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
