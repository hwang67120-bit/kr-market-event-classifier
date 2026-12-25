"""공시 찾기: 저장된 공시에서 조건(회사, 날짜, 범주)에 모두 맞는 것을 찾아 보여 준다 (docs/design.md 27번).

    python -m kmec.pipelines.find_filings --demo
    python -m kmec.pipelines.find_filings --demo --company 가나전자
    python -m kmec.pipelines.find_filings --demo --category 배당·자사주 --from 2026-12-08 --to 2026-12-11

저장소 폴더에서 실행한다. 공시·뉴스 도우미가 골라 쓸 도구 가운데 하나다. 지금은 조건을 손으로 준다.

- 자료는 읽기만 한다. DB 파일을 만들지 않고, 표 구성을 새 판으로 올리지도 않는다.
- LLM에 묻지 않는다. 인터넷을 쓰지 않는다.
- 범주는 규칙 라벨(configs/label_rules.toml)이 붙인 것으로 본다. 규칙 라벨이 아직 붙지 않은 공시는
  범주로 찾을 때 "없었다"고 하지 않고, 살피지 못했다고 건수와 함께 말한다.
- 보여 주는 날짜, 회사, 제목, 원문 주소는 저장된 문서에서만 온다. 분류 근거는 저장된 라벨로 만든다.

끝나는 값: 0 = 찾아 봤음(0건이어도), 2 = 실행할 수 없음.
"""
import argparse
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from kmec.domain.categories import CategorySet, InvalidCategories, NotACategory, category_key_of, load_categories
from kmec.domain.document import Document
from kmec.domain.filing_query import FilingQuery, InvalidFilingQuery, search_filings
from kmec.domain.label import Label
from kmec.domain.result_row import ResultRow
from kmec.domain.settings import InvalidSettings, Settings, find_config_dir, load_settings
from kmec.label.classification import classification_of
from kmec.label.rules import InvalidRules, load_rules
from kmec.pipelines.row_text import row_lines
from kmec.pipelines.text_streams import use_utf8_streams
from kmec.store.db import SchemaMismatch, open_for_reading
from kmec.store.labels import documents_with_label

TAG = "[공시 찾기]"
FILING_SOURCE = "dart"
ROWS_SHOWN_BY_DEFAULT = 20
SIMILAR_COMPANIES_SHOWN = 10   # 이름이 비슷한 회사를 몇 개까지 적을지. 더 있으면 몇 곳이 더 있는지 적는다
SEARCHED, CANNOT_RUN = 0, 2


@dataclass(frozen=True, slots=True)
class FilingsFound:
    """공시 찾기가 돌려주는 것."""
    query: FilingQuery
    labeler: str                         # 범주를 붙인 쪽
    stored: int                          # 저장된 공시 수
    without_category: int                # 범주가 붙지 않아 범주 조건을 살피지 못한 공시 수
    found_count: int                     # 조건에 모두 맞는 공시 수 (보여 주지 않은 것도 센다)
    rows: tuple[ResultRow, ...]          # 보여 줄 줄. 새 것부터
    similar_companies: tuple[str, ...]   # 이름이 같은 회사가 없을 때, 그 말이 이름에 든 회사들 (전부, 가나다순)


def _row(document: Document, label: Label | None, categories: CategorySet) -> ResultRow:
    if label is None:
        return ResultRow(document)
    return ResultRow(document, classification_of(document.title, label, categories))


def find_filings(settings: Settings, query: FilingQuery, max_rows: int = ROWS_SHOWN_BY_DEFAULT) -> FilingsFound:
    """저장된 공시에서 조건에 모두 맞는 것을 찾는다. DB가 없으면 만들지 않고 "저장된 공시 0건"으로 답한다."""
    categories = load_categories(settings.categories_file)
    labeler = load_rules(settings.rules_file, categories).labeler
    if not settings.db_file.is_file():
        return FilingsFound(query, labeler, 0, 0, 0, (), ())
    conn = open_for_reading(settings.db_file)
    try:
        searched = search_filings(query, documents_with_label(conn, labeler, FILING_SOURCE))
    finally:
        conn.close()
    rows = tuple(_row(document, label, categories) for document, label in searched.found[:max_rows])
    return FilingsFound(query, labeler, searched.stored, searched.without_category, len(searched.found), rows,
                        searched.similar_companies)


# ── 보여 주기 ─────────────────────────────────────────────────────────────────

def conditions_text(query: FilingQuery, categories: CategorySet) -> str:
    """조건을 한 줄로. 적지 않은 조건은 적지 않는다."""
    parts = []
    if query.names_company:
        parts.append(f"회사 {query.company}")
    if query.first_day is not None or query.last_day is not None:
        first = query.first_day.isoformat() if query.first_day is not None else "처음"
        last = query.last_day.isoformat() if query.last_day is not None else "끝"
        parts.append(f"날짜 {first}~{last}")
    if query.categories:
        parts.append("범주 " + ", ".join(categories.get(key).name for key in query.categories))
    return ", ".join(parts) or "없음 (모든 공시)"


def company_names_text(names: Sequence[str]) -> str:
    """회사 이름들을 한 줄로. 많으면 앞의 몇 곳만 적고 몇 곳이 더 있는지 적는다."""
    hidden = len(names) - SIMILAR_COMPANIES_SHOWN
    return ", ".join(names[:SIMILAR_COMPANIES_SHOWN]) + (f" 외 {hidden}곳" if hidden > 0 else "")


def similar_companies_text(company: str, similar_companies: Sequence[str]) -> str:
    return (f"이름이 \"{company}\"인 회사의 공시는 없습니다. "
            f"이름에 그 말이 든 회사: {company_names_text(similar_companies)}")


def summary_lines(found: FilingsFound, categories: CategorySet, dataset_name: str) -> list[str]:
    """찾은 결과를 말로 적은 줄들. 찾은 공시 하나하나는 적지 않는다."""
    query = found.query
    lines = [f"자료: {dataset_name} / 조건: {conditions_text(query, categories)}",
             f"범주를 붙인 쪽: {found.labeler}"]
    if found.stored == 0:
        return lines + ["저장된 공시가 없습니다."]
    lines.append(f"저장된 공시 {found.stored}건 가운데 조건에 모두 맞는 것 {found.found_count}건"
                 f" (보여 주는 것 {len(found.rows)}건)")
    if found.without_category:
        lines.append(f"범주가 아직 붙지 않아 살피지 못한 공시 {found.without_category}건 "
                     "(python -m kmec.pipelines.label_rules 로 붙입니다)")
    if found.similar_companies:
        lines.append(similar_companies_text(query.company, found.similar_companies))
    return lines


def report_lines(found: FilingsFound, categories: CategorySet, dataset_name: str) -> list[str]:
    lines = summary_lines(found, categories, dataset_name)
    for row in found.rows:
        lines += row_lines(row)
    return lines


# ── 명령 ──────────────────────────────────────────────────────────────────────

def _read_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kmec.pipelines.find_filings",
        description="저장된 공시에서 조건(회사, 날짜, 범주)에 모두 맞는 것을 찾아 보여 줍니다. 자료는 읽기만 합니다.")
    parser.add_argument("--company", default="", metavar="회사",
                        help="회사 이름. 저장된 이름과 같아야 합니다 (공백과 영문 대소문자는 무시)")
    parser.add_argument("--from", dest="first_day", type=date.fromisoformat, default=None, metavar="날짜",
                        help="이날부터 (예: 2026-12-08)")
    parser.add_argument("--to", dest="last_day", type=date.fromisoformat, default=None, metavar="날짜",
                        help="이날까지 (예: 2026-12-11)")
    parser.add_argument("--category", action="append", default=[], metavar="범주",
                        help="범주 이름이나 범주 키 (예: 배당·자사주). 여러 번 적으면 그 가운데 하나에 맞는 것을 찾습니다")
    parser.add_argument("--limit", type=int, default=ROWS_SHOWN_BY_DEFAULT, metavar="건수",
                        help=f"보여 줄 최대 건수 (기본 {ROWS_SHOWN_BY_DEFAULT})")
    parser.add_argument("--demo", action="store_true", help="견본 자료에서 찾습니다")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_streams()
    args = _read_arguments(argv)
    try:
        settings = load_settings(find_config_dir())
        categories = load_categories(settings.categories_file)
        query = FilingQuery(args.company, args.first_day, args.last_day,
                            tuple(category_key_of(written, categories) for written in args.category))
        found = find_filings(settings.for_demo() if args.demo else settings, query, args.limit)
    except (InvalidSettings, InvalidCategories, InvalidRules, InvalidFilingQuery, NotACategory, SchemaMismatch,
            sqlite3.Error) as error:
        print(f"{TAG} 실행할 수 없음: {error}")
        return CANNOT_RUN
    for line in report_lines(found, categories, "견본 자료" if args.demo else "실제 자료"):
        print(f"{TAG} {line}")
    return SEARCHED


if __name__ == "__main__":
    sys.exit(main())
