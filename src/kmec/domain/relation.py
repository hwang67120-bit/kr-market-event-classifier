"""종목 연관성: 뉴스 문서가, 그것을 찾아낸 검색의 종목을 직접 다루는가 (docs/design.md 23번).

뉴스는 종목 이름으로 검색해서 받는다. 검색은 기사 본문까지 찾기 때문에, 받은 제목의 대부분은
그 회사의 이름이 없는 기사다. 그런 기사도 문서로 남기고(태그로 찾을 수 있게), 종목으로 찾을 때만
"직접 관련"인 문서로 좁힌다. 종목 연관성은 저장하지 않고 읽을 때마다 제목과 종목 목록으로 정한다.
종목 목록의 줄인 이름을 고쳐도 문서를 다시 만들 필요가 없게 하려는 것이다.
"""
from collections.abc import Iterable, Mapping
from dataclasses import replace

from kmec.domain.document import Document
from kmec.domain.stocks import DIRECT, Stock


def by_code(stocks: Iterable[Stock]) -> dict[str, Stock]:
    """종목 코드 → 종목 목록의 종목."""
    return {stock.code: stock for stock in stocks}


def searched_stock(document: Document, listed_stocks: Mapping[str, Stock]) -> Stock:
    """그 문서를 찾아낸 검색의 종목.

    종목 목록의 이름들에, 문서에 적힌 회사 이름(받을 때의 이름)을 더해서 본다. 목록의 이름이 나중에 바뀌어도
    받을 때의 이름으로 부른 제목을 놓치지 않으려는 것이다. 목록에서 빠진 종목이면 문서의 회사 이름만 안다.
    """
    listed = listed_stocks.get(document.stock_code)
    if listed is None:
        return Stock(document.stock_code, document.corp_name, document.corp_name)
    if document.corp_name in listed.names:
        return listed
    return replace(listed, aliases=(*listed.aliases, document.corp_name))


def relation_of(document: Document, listed_stocks: Mapping[str, Stock]) -> str:
    """문서와, 그 문서를 찾아낸 검색의 종목 사이의 종목 연관성."""
    return searched_stock(document, listed_stocks).relation_to(document.title)


def is_direct(document: Document, listed_stocks: Mapping[str, Stock]) -> bool:
    """제목이 검색한 종목을 이름으로 부르는 문서인가."""
    return relation_of(document, listed_stocks) == DIRECT
