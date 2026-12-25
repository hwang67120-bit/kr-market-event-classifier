"""저장된 뉴스 가운데 조건(kmec.domain.news_query)에 모두 맞는 것을 고르는 일 (docs/design.md 23번, 27번).

새 대화(kmec.pipelines.news_chat)와 뉴스 찾기 도구(kmec.pipelines.find_news)가 함께 쓴다.

지키는 것.
- 조건은 하나도 버리지 않는다. 조건에 모두 맞는 뉴스만 고른다.
- 찾는 종목을 말했으면 제목이 그 회사를 이름으로 부르는 뉴스(직접 관련)만 본다.
- 태그나 사건의 종류로 찾는데 그것이 아직 붙지 않은 뉴스는 "없었다"고 하지 않고, 살피지 못한 것으로 따로 센다.
- 같은 제목은 한 번만 세고, 그 제목의 가장 새 문서를 남긴다.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from kmec.domain.document import Document
from kmec.domain.news_query import NewsQuery, has_wanted_tag
from kmec.domain.relation import is_direct
from kmec.domain.stocks import Stock
from kmec.domain.tags import Tag


@dataclass(frozen=True, slots=True)
class Searched:
    """조건으로 저장된 뉴스를 살핀 결과."""
    stored: int                        # 저장된 뉴스 문서 수
    checked: int                       # 조건을 모두 살핀 문서 수
    without_tags: int                  # 태그가 붙지 않아 살피지 못한 문서 수
    without_event: int                 # 사건의 종류가 붙지 않아 살피지 못한 문서 수
    found: tuple[Document, ...]        # 조건에 모두 맞는 뉴스. 새 것부터, 같은 제목은 한 번만


def _of_wanted_stock_and_day(query: NewsQuery, document: Document, listed: Mapping[str, Stock]) -> bool:
    if query.stocks and not (document.stock_code in {stock.code for stock in query.stocks}
                             and is_direct(document, listed)):
        return False
    return query.days is None or document.pub_date in query.days


def search(query: NewsQuery, documents: Iterable[Document], listed: Mapping[str, Stock],
           tags_by_doc: Mapping[str, frozenset[Tag]], event_by_doc: Mapping[str, str]) -> Searched:
    """문서들 가운데 조건에 모두 맞는 것을 찾는다. documents는 새 것부터 온다."""
    stored = checked = without_tags = without_event = 0
    found: dict[str, Document] = {}      # 제목 → 그 제목의 가장 새 문서
    for document in documents:
        stored += 1
        if not _of_wanted_stock_and_day(query, document, listed):
            continue
        tags, event = tags_by_doc.get(document.doc_id), event_by_doc.get(document.doc_id)
        if query.tags and tags is None:
            without_tags += 1
            continue
        if query.events and event is None:
            without_event += 1
            continue
        checked += 1
        if query.tags and not has_wanted_tag(query.tags, tags):
            continue
        if query.events and event not in query.events:
            continue
        found.setdefault(document.title, document)
    return Searched(stored, checked, without_tags, without_event, tuple(found.values()))
