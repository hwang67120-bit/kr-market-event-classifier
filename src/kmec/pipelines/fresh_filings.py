"""공시를 새로 받아 찾기: 말을 받은 그 자리에서 DART 공시검색에 물어, 받은 공시에서 찾는다 (docs/design.md 27번).

명령이 아니다. 공시·뉴스 도우미(kmec.pipelines.helper)가 쓴다.

- 회사를 말했으면 그 회사의 공시만 묻는다. 요청은 한 번이다 (새 것부터 100건).
  회사는 받아 둔 회사 고유번호 파일에서 이름이나 종목 코드로 찾는다 (kmec.pipelines.corp_codes).
- 회사를 말하지 않았으면 기간의 공시를 새 것부터, 설정에 정한 쪽 수까지 받는다. 다 받지 못했으면 어디까지 닿았는지 알린다.
- 날짜를 말하지 않았으면 회사가 있을 때는 최근 1년, 없을 때는 최근 7일을 묻는다.
- 받은 것은 저장하지 않는다. 실제 자료(data/kmec.db)는 읽지도 쓰지도 않는다.
- 범주는 받은 제목에 규칙 라벨(configs/label_rules.toml)을 그 자리에서 적용해 붙인다. 저장된 공시와 같은 규칙이다.
- 종목 코드가 없는 회사의 공시(상장되지 않은 회사, 펀드 등)는 문서가 되지 못하므로 빼고, 뺀 건수를 센다.
- 요청 수 상한은 받는 쪽(DartClient)이 지킨다.
"""
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Protocol

from kmec.collect.dart import RecentFilings
from kmec.collect.normalize import Exclusion, dart_document
from kmec.domain.categories import CategorySet
from kmec.domain.corp_codes import ListedCompany, find_listed_company
from kmec.domain.filing_query import FilingQuery, search_filings
from kmec.domain.result_row import ResultRow
from kmec.domain.source_url import source_url
from kmec.label.classification import classification_of
from kmec.label.rules import RuleSet

FILING_SOURCE = "dart"
PAGES_WITH_COMPANY = 1              # 회사를 말한 말 하나에 받는 쪽 수
DAYS_BACK_WITH_COMPANY = 365        # 날짜를 말하지 않았을 때 묻는 기간: 회사를 말했으면 최근 1년
DAYS_ASKED_WITHOUT_COMPANY = 7      # 회사를 말하지 않았으면 오늘을 포함해 7일
MAX_DAYS_WITHOUT_COMPANY = 90       # DART는 회사 없이 묻는 기간을 3개월로 막는다. 넘으면 묻지 않는다


class UnknownCompany(ValueError):
    """말한 회사가 받아 둔 회사 고유번호 파일에 없다. similar는 그 말이 이름에 든 회사들이다."""

    def __init__(self, name: str, similar: tuple[str, ...]):
        super().__init__(f"회사 고유번호 파일에 이름이 \"{name}\"인 회사가 없습니다")
        self.name = name
        self.similar = similar


class PeriodTooLong(ValueError):
    """회사를 말하지 않고 물은 기간이 DART가 받아 주는 것보다 길다."""


class RecentFilingSource(Protocol):
    """기간의 공시를 새 것부터 내주는 것. DART 수집기가 이 모양이다."""
    requests_made: int

    def fetch_recent(self, first: date, last: date, *, corp_code: str = "", max_pages: int = 1) -> RecentFilings: ...


@dataclass(frozen=True, slots=True)
class FreshFilings:
    """공시를 새로 받아 찾는 데 쓰는 것들. 프로그램이 떠 있는 동안 하나를 함께 쓴다 (요청 수를 함께 세려고)."""
    source: RecentFilingSource
    companies: tuple[ListedCompany, ...]    # 받아 둔 회사 고유번호 파일의 상장 회사들
    rules: RuleSet                          # 받은 제목에 범주를 붙일 규칙
    max_pages: int                          # 회사를 말하지 않은 말 하나에 받는 쪽 수의 상한


@dataclass(frozen=True, slots=True)
class FreshFilingsFound:
    """공시를 새로 받아 찾은 결과."""
    query: FilingQuery                  # 찾은 조건. 회사를 말했으면 회사 이름은 DART의 정식 명칭이다
    company: ListedCompany | None       # 말한 회사. 말하지 않았으면 None
    first_day: date                     # DART에 물은 기간
    last_day: date
    received: int                       # DART가 준 공시 수
    pages: int                          # 받은 쪽 수 (한 쪽이 요청 한 번)
    reported_total: int                 # DART가 알려 준, 그 기간의 총 건수
    complete: bool                      # 그 기간의 공시를 모두 받았는가
    oldest_received: date | None        # 받은 것 가운데 가장 옛 접수일. 받은 것이 없으면 None
    not_documents: int                  # 종목 코드가 없는 등, 문서가 되지 못해 뺀 수
    labeler: str                        # 범주를 붙인 쪽
    found_count: int                    # 조건에 모두 맞는 공시 수 (보여 주지 않은 것도 센다)
    rows: tuple[ResultRow, ...]         # 보여 줄 줄. 새 것부터


def _period(query: FilingQuery, has_company: bool, today: date) -> tuple[date, date]:
    """DART에 물을 기간. 말하지 않은 쪽은 정해 둔 날 수로 채운다."""
    back = DAYS_BACK_WITH_COMPANY if has_company else DAYS_ASKED_WITHOUT_COMPANY - 1
    last = query.last_day or max(today, query.first_day or today)
    first = query.first_day or last - timedelta(days=back)
    if not has_company and (last - first).days > MAX_DAYS_WITHOUT_COMPANY:
        raise PeriodTooLong(f"회사를 말하지 않으면 {MAX_DAYS_WITHOUT_COMPANY}일까지만 물을 수 있습니다 "
                            f"(물으려던 기간: {first}~{last})")
    return first, last


def find_fresh_filings(fresh: FreshFilings, query: FilingQuery, stock_code: str, today: date,
                       categories: CategorySet, max_rows: int) -> FreshFilingsFound:
    """DART에 물어 받은 공시에서 조건에 모두 맞는 것을 찾는다.

    stock_code는 말한 회사가 종목 목록의 종목일 때 그 종목 코드다 (없으면 빈 글). 이름보다 먼저 본다.
    회사를 말했는데 회사 고유번호 파일에 없으면 UnknownCompany, 기간이 너무 길면 PeriodTooLong.
    """
    company = None
    if query.names_company:
        match = find_listed_company(fresh.companies, query.company, stock_code)
        if match.company is None:
            raise UnknownCompany(query.company, match.similar)
        company = match.company
        query = replace(query, company=company.name)
    first, last = _period(query, company is not None, today)
    recent = fresh.source.fetch_recent(first, last, corp_code=company.corp_code if company else "",
                                       max_pages=PAGES_WITH_COMPANY if company else fresh.max_pages)
    filings, not_documents = [], 0
    for item in recent.items:
        document = dart_document(item["rcept_no"], item)
        if isinstance(document, Exclusion):
            not_documents += 1
            continue
        document = replace(document, source_url=source_url(FILING_SOURCE, item["rcept_no"]))
        filings.append((document, fresh.rules.label_title(document.doc_id, document.title)))
    # 회사는 DART가 고유번호로 이미 걸렀다. DART가 주는 종목명은 정식 명칭과 다를 수 있어 이름으로 다시 거르지 않는다
    searched = search_filings(replace(query, company=""), filings)
    rows = tuple(ResultRow(document, classification_of(document.title, label, categories))
                 for document, label in searched.found[:max_rows])
    received_days = [datetime.strptime(item["rcept_dt"], "%Y%m%d").date() for item in recent.items]
    return FreshFilingsFound(query, company, first, last, len(recent.items), recent.pages_fetched,
                             recent.reported_total, recent.complete, min(received_days, default=None),
                             not_documents, fresh.rules.labeler, len(searched.found), rows)
