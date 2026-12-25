"""뉴스 찾기: 저장된 뉴스 제목에서 조건(종목, 날짜, 태그, 사건의 종류)에 모두 맞는 것을 찾아 보여 준다
(docs/design.md 27번).

    python -m kmec.pipelines.find_news --stock 삼성전자
    python -m kmec.pipelines.find_news --stock 삼성전자 --from 2026-12-18 --to 2026-12-19
    python -m kmec.pipelines.find_news --tag 반도체/HBM --event 수주·공급계약

저장소 폴더에서 실행한다. 공시·뉴스 도우미가 골라 쓸 도구 가운데 하나다. 지금은 조건을 손으로 준다.
새 대화(news_chat)와 같은 계산(kmec.domain.news_search)으로 찾는다. 대화는 말에서 조건을 알아듣고, 여기서는 조건을 직접 받는다.

- 자료는 읽기만 한다. DB 파일을 만들지 않고, 표 구성을 새 판으로 올리지도 않는다.
- LLM에 묻지 않는다. 인터넷을 쓰지 않는다. 태그와 사건의 종류는 미리 붙여 둔 것(tag_news, label_llm)을 읽는다.
- 종목을 주면 제목이 그 회사를 이름으로 부르는 뉴스(직접 관련)만 본다.
- 태그나 사건의 종류로 찾는데 그것이 아직 붙지 않은 뉴스는 "없었다"고 하지 않고, 살피지 못했다고 건수와 함께 말한다.
- 같은 제목은 한 번만 세고 한 번만 보여 준다.
- 제목에 회사 이름이 없는 뉴스(종목 미확인)에는 회사 이름을 붙여 보여 주지 않는다.
- 보여 주는 날짜, 회사, 제목, 원문 주소는 저장된 문서에서만 온다. 분류 근거는 저장된 LLM 라벨로 만든다.

끝나는 값: 0 = 찾아 봤음(0건이어도), 2 = 실행할 수 없음.
"""
import argparse
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from kmec.domain.categories import (
    PARSE_FAIL,
    PARSE_FAIL_NAME,
    CategorySet,
    InvalidCategories,
    NotACategory,
    category_key_of,
    load_categories,
)
from kmec.domain.document import Document
from kmec.domain.label import Label
from kmec.domain.news_query import InvalidDayRange, NewsQuery, days_between
from kmec.domain.news_search import search
from kmec.domain.relation import by_code, is_direct
from kmec.domain.result_row import Classification, ResultRow
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.domain.stocks import InvalidStocks, NotAListedStock, Stock, listed_stock, load_stocks
from kmec.domain.tags import InvalidTags, Tag, TagSet, load_tags
from kmec.label.llm import labeler_name
from kmec.label.llm_evidence import llm_evidence
from kmec.label.tag_llm import tagger_name
from kmec.pipelines.row_text import NEWS_SOURCE, row_lines
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import SchemaMismatch, open_for_reading
from kmec.store.labels import documents_with_label
from kmec.store.news_tags import tags_by_document

TAG = "[뉴스 찾기]"
ROWS_SHOWN_BY_DEFAULT = 20
SEARCHED, CANNOT_RUN = 0, 2


@dataclass(frozen=True, slots=True)
class NewsFound:
    """뉴스 찾기가 돌려주는 것."""
    query: NewsQuery
    tagger: str                   # 태그를 붙인 쪽
    event_labeler: str            # 사건의 종류를 붙인 쪽
    stored: int                   # 저장된 뉴스 수
    checked: int                  # 조건을 모두 살핀 뉴스 수
    without_tags: int             # 태그가 붙지 않아 태그 조건을 살피지 못한 뉴스 수
    without_event: int            # 사건의 종류가 붙지 않아 그 조건을 살피지 못한 뉴스 수
    found_count: int              # 조건에 모두 맞는 제목 수 (같은 제목은 한 번. 보여 주지 않은 것도 센다)
    rows: tuple[ResultRow, ...]   # 보여 줄 줄. 새 것부터

    @property
    def could_check_nothing(self) -> bool:
        """조건을 살필 수 있는 뉴스가 하나도 없었는가. 그렇다면 0건은 "없다"는 뜻이 아니다."""
        return self.checked == 0 and bool(self.without_tags or self.without_event)


def _classification(title: str, label: Label | None, categories: CategorySet) -> Classification | None:
    if label is None:
        return None
    name = PARSE_FAIL_NAME if label.category == PARSE_FAIL else categories.get(label.category).name
    return Classification(label.labeler, label.category, name, llm_evidence(title, label, categories))


def _row(document: Document, label: Label | None, tags: frozenset[Tag] | None, listed: Mapping[str, Stock],
         categories: CategorySet) -> ResultRow:
    return ResultRow(document, _classification(document.title, label, categories),
                     tags=None if tags is None else tuple(sorted(tags)),
                     is_company_named=is_direct(document, listed))


def find_news(settings: Settings, query: NewsQuery, max_rows: int = ROWS_SHOWN_BY_DEFAULT) -> NewsFound:
    """저장된 뉴스에서 조건에 모두 맞는 것을 찾는다. DB가 없으면 만들지 않고 "저장된 뉴스 0건"으로 답한다."""
    categories = load_categories(settings.categories_file)
    listed = by_code(load_stocks(settings.stocks_file))
    tagger = tagger_name(settings.llm.model, settings.tags.prompt_version, settings.tags.method,
                         load_tags(settings.tags_file))
    event_labeler = labeler_name(settings.llm.model, settings.llm.prompt_version)
    if not settings.db_file.is_file():
        return NewsFound(query, tagger, event_labeler, 0, 0, 0, 0, 0, ())
    conn = open_for_reading(settings.db_file)
    try:
        news = documents_with_label(conn, event_labeler, NEWS_SOURCE)      # 새 것부터
        tags_by_doc = tags_by_document(conn, NEWS_SOURCE, tagger)
    finally:
        conn.close()
    label_by_doc = {document.doc_id: label for document, label in news if label is not None}
    event_by_doc = {doc_id: label.category for doc_id, label in label_by_doc.items()}
    searched = search(query, [document for document, _ in news], listed, tags_by_doc, event_by_doc)
    rows = tuple(_row(document, label_by_doc.get(document.doc_id), tags_by_doc.get(document.doc_id), listed, categories)
                 for document in searched.found[:max_rows])
    return NewsFound(query, tagger, event_labeler, searched.stored, searched.checked, searched.without_tags,
                     searched.without_event, len(searched.found), rows)


# ── 보여 주기 ─────────────────────────────────────────────────────────────────

def conditions_text(query: NewsQuery, categories: CategorySet) -> str:
    """조건을 한 줄로. 주지 않은 조건은 적지 않는다."""
    parts = []
    if query.stocks:
        parts.append("종목 " + ", ".join(stock.name for stock in query.stocks))
    if query.days is not None:
        first = "처음" if query.days.first == date.min else query.days.first.isoformat()
        last = "끝" if query.days.last == date.max else query.days.last.isoformat()
        parts.append(f"날짜 {first}~{last}")
    if query.tags:
        parts.append("태그 " + ", ".join(str(tag) for tag in sorted(query.tags)))
    if query.events:
        parts.append("사건의 종류 " + ", ".join(categories.get(key).name for key in query.events))
    return ", ".join(parts) or "없음 (모든 뉴스)"


def report_lines(found: NewsFound, categories: CategorySet, dataset_name: str) -> list[str]:
    lines = [f"자료: {dataset_name} / 조건: {conditions_text(found.query, categories)}",
             f"태그를 붙인 쪽: {found.tagger}",
             f"사건의 종류를 붙인 쪽: {found.event_labeler}"]
    if found.stored == 0:
        return lines + ["저장된 뉴스가 없습니다."]
    lines.append(f"저장된 뉴스 {found.stored}건 가운데 조건에 모두 맞는 것 {found.found_count}건"
                 f" (같은 제목은 한 번만 셈. 보여 주는 것 {len(found.rows)}건)")
    if found.without_tags:
        lines.append(f"태그가 아직 붙지 않아 살피지 못한 뉴스 {found.without_tags}건 "
                     "(python -m kmec.pipelines.tag_news 로 붙입니다)")
    if found.without_event:
        lines.append(f"사건의 종류가 아직 붙지 않아 살피지 못한 뉴스 {found.without_event}건 "
                     "(python -m kmec.pipelines.label_llm --source news 로 붙입니다)")
    if found.could_check_nothing:
        lines.append("조건을 살필 수 있는 뉴스가 하나도 없었습니다. 0건은 없다는 뜻이 아닙니다.")
    for row in found.rows:
        lines += row_lines(row)
    return lines


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.find_news",
        description="저장된 뉴스 제목에서 조건(종목, 날짜, 태그, 사건의 종류)에 모두 맞는 것을 찾아 보여 줍니다. "
                    "자료는 읽기만 합니다.")
    parser.add_argument("--stock", action="append", default=[], metavar="종목",
                        help="종목 목록의 종목 이름 (예: 삼성전자). 여러 번 적으면 그 가운데 하나의 뉴스를 찾습니다")
    parser.add_argument("--from", dest="first_day", type=date.fromisoformat, default=None, metavar="날짜",
                        help="이날부터 (예: 2026-12-18)")
    parser.add_argument("--to", dest="last_day", type=date.fromisoformat, default=None, metavar="날짜",
                        help="이날까지 (예: 2026-12-19)")
    parser.add_argument("--tag", action="append", default=[], metavar="태그",
                        help="태그 (예: 반도체, 반도체/HBM). 여러 번 적으면 그 가운데 하나가 붙은 뉴스를 찾습니다")
    parser.add_argument("--event", action="append", default=[], metavar="사건의 종류",
                        help="범주 이름이나 범주 키 (예: 수주·공급계약). 여러 번 적으면 그 가운데 하나인 뉴스를 찾습니다")
    parser.add_argument("--limit", type=int, default=ROWS_SHOWN_BY_DEFAULT, metavar="건수",
                        help=f"보여 줄 최대 건수 (기본 {ROWS_SHOWN_BY_DEFAULT})")
    parser.add_argument("--demo", action="store_true", help="견본 자료에서 찾습니다 (견본 자료에는 지금 뉴스가 없습니다)")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")
    return args


def query_from(args: argparse.Namespace, stocks: Sequence[Stock], tag_set: TagSet,
               categories: CategorySet) -> NewsQuery:
    """명령에 손으로 적은 조건을 뉴스 조건으로 바꾼다. 목록에 없는 종목, 태그, 사건의 종류는 오류로 올린다."""
    wanted = dict.fromkeys(listed_stock(stocks, written) for written in args.stock)      # 같은 종목을 두 번 적어도 한 번
    return NewsQuery(stocks=tuple(wanted),
                     days=days_between(args.first_day, args.last_day),
                     tags=frozenset(tag_set.parse(written) for written in args.tag),
                     events=tuple(dict.fromkeys(category_key_of(written, categories) for written in args.event)))


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        settings = load_settings(find_config_dir())
        categories = load_categories(settings.categories_file)
        query = query_from(args, load_stocks(settings.stocks_file), load_tags(settings.tags_file), categories)
        found = find_news(settings.for_demo() if args.demo else settings, query, args.limit)
    except (InvalidSettings, InvalidCategories, InvalidStocks, InvalidTags, NotACategory, NotAListedStock,
            InvalidDayRange, SchemaMismatch, sqlite3.Error) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return CANNOT_RUN
    for line in report_lines(found, categories, "견본 자료" if args.demo else "실제 자료"):
        print(f"{TAG} {line}")
    return SEARCHED


if __name__ == "__main__":
    sys.exit(main())
