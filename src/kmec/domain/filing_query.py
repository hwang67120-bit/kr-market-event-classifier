"""공시 찾기의 조건과, 저장된 공시 가운데 그 조건에 모두 맞는 것을 고르는 일 (docs/design.md 27번).

조건은 셋이다: 회사, 날짜, 범주. 적지 않은 조건은 살피지 않는다. 적은 조건은 하나도 버리지 않는다.

- 회사: 저장된 회사 이름과 같아야 맞다. 공백과 영문 대소문자는 무시한다. "삼성"은 "삼성전자"와 같지 않다.
  이름이 같은 회사의 공시가 하나도 없으면, 그 말이 이름에 든 회사들을 따로 알려 준다. 찾은 것으로 치지는 않는다.
- 날짜: 첫날과 끝날을 둘 다 포함한다. 한쪽만 적어도 된다.
- 범주: 적은 범주 가운데 하나가 붙어 있으면 맞다. 범주가 아직 붙지 않은 공시는 "없었다"고 하지 않고,
  살피지 못한 것으로 따로 센다.
"""
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime

from kmec.domain.document import Document
from kmec.domain.label import Label


class InvalidFilingQuery(ValueError):
    """공시 찾기의 조건이 형식에 맞지 않는다."""


def _require_day(name: str, day: object) -> None:
    # datetime은 date의 하위 형식이라 따로 막는다. 문서의 날짜가 날짜만이기 때문이다.
    if day is not None and (not isinstance(day, date) or isinstance(day, datetime)):
        raise InvalidFilingQuery(f"{name}은 날짜이거나 없어야 합니다: {day!r}")


@dataclass(frozen=True, slots=True)
class FilingQuery:
    company: str = ""                    # 회사 이름. 비어 있으면 모든 회사
    first_day: date | None = None        # 이날부터 (이날 포함). 없으면 처음부터
    last_day: date | None = None         # 이날까지 (이날 포함). 없으면 끝까지
    categories: tuple[str, ...] = ()     # 범주 키. 비어 있으면 모든 범주

    def __post_init__(self) -> None:
        if not isinstance(self.company, str):
            raise InvalidFilingQuery(f"회사 이름은 글자여야 합니다: {self.company!r}")
        _require_day("첫날", self.first_day)
        _require_day("끝날", self.last_day)
        if self.first_day is not None and self.last_day is not None and self.first_day > self.last_day:
            raise InvalidFilingQuery(f"첫날이 끝날보다 늦습니다: {self.first_day} > {self.last_day}")
        if not isinstance(self.categories, tuple) or not all(isinstance(key, str) and key for key in self.categories):
            raise InvalidFilingQuery(f"범주는 범주 키의 묶음(tuple)이어야 합니다: {self.categories!r}")

    @property
    def names_company(self) -> bool:
        return bool(_squeezed(self.company))

    def includes_day(self, day: date) -> bool:
        return (self.first_day is None or self.first_day <= day) and (self.last_day is None or day <= self.last_day)


@dataclass(frozen=True, slots=True)
class FilingSearch:
    """조건으로 저장된 공시를 살핀 결과."""
    stored: int                                       # 저장된 공시 수
    without_category: int                             # 범주가 붙지 않아 범주 조건을 살피지 못한 공시 수
    found: tuple[tuple[Document, Label | None], ...]  # 조건에 모두 맞는 공시와 그 라벨. 받은 순서 그대로
    similar_companies: tuple[str, ...] = ()           # 이름이 같은 회사가 없을 때, 그 말이 이름에 든 회사들 (가나다순)


def _squeezed(name: str) -> str:
    """견줄 때 쓰는 꼴: 공백을 모두 떼고 영문은 소문자로."""
    return "".join(name.split()).casefold()


def is_same_company(wanted: str, corp_name: str) -> bool:
    return _squeezed(wanted) == _squeezed(corp_name)


def search_filings(query: FilingQuery, filings: Iterable[tuple[Document, Label | None]]) -> FilingSearch:
    """공시들 가운데 조건에 모두 맞는 것을 고른다. filings는 (공시, 그 공시의 라벨 또는 None)이다."""
    stored = without_category = 0
    found: list[tuple[Document, Label | None]] = []
    has_same_company = False
    similar: set[str] = set()
    for document, label in filings:
        stored += 1
        if query.names_company:
            if not is_same_company(query.company, document.corp_name):
                if _squeezed(query.company) in _squeezed(document.corp_name):
                    similar.add(document.corp_name)
                continue
            has_same_company = True
        if not query.includes_day(document.pub_date):
            continue
        if query.categories:
            if label is None:
                without_category += 1
                continue
            if label.category not in query.categories:
                continue
        found.append((document, label))
    similar_companies = () if has_same_company else tuple(sorted(similar))
    return FilingSearch(stored, without_category, tuple(found), similar_companies)
