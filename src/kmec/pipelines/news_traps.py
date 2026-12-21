"""함정 검사: 답을 아는 지어낸 제목으로, 뉴스가 그 종목의 기사인지 제대로 가려 내는지 잰다.

    python -m kmec.pipelines.news_traps

저장소 폴더에서 실행한다. 인터넷을 쓰지 않는다.
함정은 수집이 쓰는 것과 같은 모양의 원본으로 임시 폴더에 써 넣고, 실제 정제 코드를 그대로 돌린 다음
문서마다 종목 연관성(kmec.domain.relation)을 본다. 실제 자료(data/)에는 함정이 들어가지 않는다.
"남음"은 그 종목의 기사(직접 관련)로 본 것이고, "걸러짐"은 종목 미확인으로 보았거나 정제에서 뺀 것이다.
하나라도 틀리면(진짜가 걸러졌거나 가짜가 남았으면) 실패로 끝난다.
"""
import argparse
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from kmec.collect.checks import verify_counts
from kmec.collect.news import NewsItem
from kmec.collect.normalize import normalize
from kmec.domain.document import news_doc_id
from kmec.domain.relation import by_code, relation_of
from kmec.domain.settings import find_config_dir, load_settings
from kmec.domain.stocks import DIRECT, RELATION_NAMES, Stock, load_stocks
from kmec.domain.traps import InvalidTraps, Trap, load_traps
from kmec.pipelines.collect import NEWS_SOURCE, news_record
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.clock import KST
from kmec.store.db import connect, exclusion_reasons, get_document
from kmec.store.raw_files import append_raw

# 함정에 붙이는 지어낸 시각과 주소. 실제 기사와 겹치지 않는 값이다.
TRAP_MOMENT = datetime(2000, 1, 1, 9, 0, tzinfo=KST)
TRAP_LINK = "https://trap.invalid/{number}"


@dataclass(frozen=True, slots=True)
class TrapOutcome:
    trap: Trap
    was_kept: bool
    reason: str   # 걸러진 사유: 정제에서 뺀 사유이거나 "종목 미확인". 남았으면 빈 글자

    @property
    def passed(self) -> bool:
        return self.was_kept == self.trap.should_be_kept


@dataclass(frozen=True, slots=True)
class KindScore:
    kind: str
    should_be_kept: bool
    passed: int
    total: int


def _trap_records(traps: Sequence[Trap], stocks: Sequence[Stock]) -> list[tuple[str, dict]]:
    """함정마다 수집이 쓰는 것과 같은 모양의 원본 한 줄을 만든다."""
    stock_by_code = {stock.code: stock for stock in stocks}
    unknown = sorted({trap.stock_code for trap in traps} - set(stock_by_code))
    if unknown:
        raise InvalidTraps(f"함정의 종목이 종목 목록에 없습니다: {unknown}")
    records = []
    for number, trap in enumerate(traps, start=1):
        link = TRAP_LINK.format(number=number)
        item = NewsItem(title=trap.title, link=link, original_link=link, published_at=TRAP_MOMENT)
        records.append(news_record(stock_by_code[trap.stock_code], item))
    return records


def run_traps(traps: Sequence[Trap], stocks: Sequence[Stock], work_dir: Path) -> list[TrapOutcome]:
    """함정을 work_dir에 원본으로 써 넣고 정제를 돌린 뒤, 함정마다 남았는지 걸러졌는지 돌려준다."""
    records = _trap_records(traps, stocks)
    raw_dir = work_dir / "raw"
    append_raw(raw_dir, NEWS_SOURCE, TRAP_MOMENT.date(), records, fetched_at=TRAP_MOMENT)
    conn = connect(work_dir / "traps.db")
    try:
        normalize(conn, raw_dir, NEWS_SOURCE)
        verify_counts(conn, raw_dir, NEWS_SOURCE)
        excluded_for = exclusion_reasons(conn, NEWS_SOURCE)
        documents = {key: get_document(conn, news_doc_id(payload["stock_code"], payload["link"]))
                     for key, payload in records}
    finally:
        conn.close()
    listed_stocks = by_code(stocks)
    outcomes = []
    for trap, (key, _) in zip(traps, records, strict=True):
        document = documents[key]
        if document is None:
            outcomes.append(TrapOutcome(trap, was_kept=False, reason=excluded_for.get(key, "")))
            continue
        relation = relation_of(document, listed_stocks)
        is_direct = relation == DIRECT
        outcomes.append(TrapOutcome(trap, was_kept=is_direct, reason="" if is_direct else RELATION_NAMES[relation]))
    return outcomes


def scores_by_kind(outcomes: Sequence[TrapOutcome]) -> list[KindScore]:
    """함정 종류별 점수. 진짜(남아야 하는 것)를 먼저, 그 안에서는 파일에 처음 나온 순서."""
    groups: dict[tuple[bool, str], list[TrapOutcome]] = {}
    for outcome in outcomes:
        groups.setdefault((outcome.trap.should_be_kept, outcome.trap.kind), []).append(outcome)
    scores = [KindScore(kind, should_be_kept, sum(o.passed for o in group), len(group))
              for (should_be_kept, kind), group in groups.items()]
    return sorted(scores, key=lambda score: not score.should_be_kept)   # 같은 쪽 안의 순서는 그대로


def _print_report(outcomes: Sequence[TrapOutcome]) -> None:
    for should_be_kept, name, verb in ((True, "진짜 (남아야 함)", "남음"), (False, "가짜 (걸러져야 함)", "걸러 냄")):
        side = [o for o in outcomes if o.trap.should_be_kept == should_be_kept]
        print(f"[함정] {name}: {len(side)}개 중 {sum(o.passed for o in side)}개 {verb}")
        for score in scores_by_kind(side):
            print(f"[함정]   {score.kind}: {score.passed}/{score.total}")
    failed = [o for o in outcomes if not o.passed]
    for outcome in failed:
        what = f"진짜인데 걸러짐 (사유 {outcome.reason})" if outcome.trap.should_be_kept else "가짜인데 남음"
        print(f"[함정] 틀림 — {what}: {outcome.trap.stock_code} [{outcome.trap.kind}] {outcome.trap.title}")
    print(f"[함정] 결과: {len(outcomes)}개 중 {len(outcomes) - len(failed)}개 맞음"
          + ("" if not failed else f", {len(failed)}개 틀림"))


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    argparse.ArgumentParser(
        prog="python -m kmec.pipelines.news_traps",
        description="답을 아는 지어낸 제목(함정)을 뉴스 정제에 넣어, 제대로 가려 내는지 잽니다.",
    ).parse_args(argv)
    settings = load_settings(find_config_dir())
    stocks = load_stocks(settings.stocks_file)
    traps = load_traps(settings.news_traps_file)
    with tempfile.TemporaryDirectory(prefix="kmec-traps-") as work_dir:
        outcomes = run_traps(traps, stocks, Path(work_dir))
    _print_report(outcomes)
    return 0 if all(outcome.passed for outcome in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
