"""받아 둔 원본을 문서로 바꾸고, 건수가 맞는지 검사한다.

    python -m kmec.pipelines.normalize dart
    python -m kmec.pipelines.normalize dart --stocks 000001,000002
    python -m kmec.pipelines.normalize news

저장소 폴더에서 실행한다. 인터넷을 쓰지 않는다. 몇 번을 다시 돌려도 결과가 같다.
건수가 맞지 않으면(원본 ≠ 문서 + 뺀 것) 실패로 끝난다.

뉴스는 제목에 회사 이름이 없어도 문서가 된다. 그전 규칙으로 빼 두었던 원본이 있으면 이 명령이 문서로 옮긴다.
문서가 검색한 종목을 직접 다루는지(종목 연관성)는 저장하지 않고 건수만 세어 보여 준다 (docs/design.md 23번).
"""
import argparse
import sqlite3
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from kmec.collect.checks import raw_summary, verify_counts
from kmec.collect.normalize import RETIRED_REASONS, normalize
from kmec.domain.relation import by_code, relation_of
from kmec.domain.settings import Settings, find_config_dir, load_settings
from kmec.domain.stocks import DIRECT, RELATION_NAMES, UNKNOWN, load_stocks
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import connect, documents_per_stock, iter_documents
from kmec.store.runs import current_commit, record_run

# 출처마다 빈 칸을 세어 볼 항목
_BLANK_FIELDS = {
    "dart": ("stock_code", "corp_name", "report_nm"),
    "news": ("stock_code", "corp_name", "title", "link"),
}
NEWS_SOURCE = "news"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def count_news_by_relation(settings: Settings, conn: sqlite3.Connection) -> dict[str, int]:
    """뉴스 문서를 종목 연관성별로 센다. 지금의 종목 목록으로 정한 것이다."""
    listed_stocks = by_code(load_stocks(settings.stocks_file))
    counts = {DIRECT: 0, UNKNOWN: 0}
    for document in iter_documents(conn, source=NEWS_SOURCE):
        counts[relation_of(document, listed_stocks)] += 1
    return counts


def normalize_source(settings: Settings, conn: sqlite3.Connection, source: str, *,
                     now: Callable[[], datetime] = _utc_now) -> dict:
    """원본 → 문서. 끝나면 건수를 검사하고, 맞지 않으면 실행을 실패로 남긴다."""
    config = {"source": source, "retired_reasons": sorted(RETIRED_REASONS)}
    with record_run(conn, f"normalize_{source}", code_commit=current_commit(settings.repo_dir),
                    config=config, clock=now) as run:
        result = normalize(conn, settings.raw_dir, source)
        run.counts.update(result.as_counts())
        raw = raw_summary(settings.raw_dir, source, _BLANK_FIELDS.get(source, ()))
        run.counts["raw"] = {k: v for k, v in raw.items() if k != "per_day"}
        run.counts["check"] = verify_counts(conn, settings.raw_dir, source)
        if source == NEWS_SOURCE:
            run.counts["by_relation"] = count_news_by_relation(settings, conn)
        return dict(run.counts)


def _print_report(source: str, counts: dict, stocks: list[tuple[str, str, int]] | None) -> None:
    raw, check = counts["raw"], counts["check"]
    print(f"[{source}] 원본: {raw['records']}줄, 키 {raw['keys']}개, "
          f"{raw['days']}일 ({raw['first_day'] or '-'} ~ {raw['last_day'] or '-'}), "
          f"내용이 바뀌어 다시 온 줄 {raw['later_versions']}")
    print(f"[{source}] 원본의 빈 칸: " + (", ".join(f"{k}={v}" for k, v in raw["blank"].items()) or "-"))
    print(f"[{source}] 이번에 새로: 문서 {counts['documents_new']}, 뺀 것 {counts['excluded_new']} "
          f"(이미 있던 것: 문서 {counts['documents_existing']}, 뺀 것 {counts['excluded_existing']})")
    if counts["excluded_released"]:
        print(f"[{source}] 그전 규칙으로 빼 두었다가 이번에 문서가 된 것: {counts['excluded_released']}")
    print(f"[{source}] 검사 통과: 원본 {check['raw_keys']} = 문서 {check['documents']} "
          f"+ 뺀 것 {check['excluded']}")
    for reason, count in check["excluded_by_reason"].items():
        print(f"[{source}]   뺀 사유 {reason}: {count}")
    for relation, count in counts.get("by_relation", {}).items():
        print(f"[{source}]   종목 연관성 {RELATION_NAMES[relation]}: {count}")
    if stocks is not None:
        print(f"[{source}] 종목별 문서 수")
        for stock_code, corp_name, count in stocks:
            print(f"[{source}]   {stock_code} {corp_name or '(문서 없음)'}: {count}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(prog="python -m kmec.pipelines.normalize",
                                     description="받아 둔 원본을 문서로 바꾸고 건수를 검사합니다.")
    parser.add_argument("source", choices=sorted(_BLANK_FIELDS), help="출처")
    parser.add_argument("--stocks", default=None,
                        help="종목별 문서 수를 볼 종목 코드들 (쉼표로 구분)")
    args = parser.parse_args(argv)

    settings = load_settings(find_config_dir())
    conn = connect(settings.db_file)
    try:
        counts = normalize_source(settings, conn, args.source)
        stocks = None
        if args.stocks is not None:
            codes = [code.strip() for code in args.stocks.split(",") if code.strip()]
            stocks = documents_per_stock(conn, args.source, codes)
    finally:
        conn.close()
    _print_report(args.source, counts, stocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
