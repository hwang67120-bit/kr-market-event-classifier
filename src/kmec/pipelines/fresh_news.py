"""새로 받아 찾기: 말을 받은 그 자리에서 네이버 뉴스 검색에 물어, 받은 제목에서 찾는다 (docs/design.md 27번).

명령이 아니다. 공시·뉴스 도우미(kmec.pipelines.helper)가 쓴다.

- 요청은 말 하나에 한 번이다 (가장 새 기사부터 한 쪽). 요청 수 상한은 받는 쪽(NewsSource)이 지킨다.
- 받은 것은 저장하지 않는다. 실제 자료(data/)는 읽지도 쓰지도 않는다.
- 제목은 저장할 때와 같은 방법으로 다듬는다 (kmec.collect.normalize.clean_news_title).
- 종목 목록의 종목을 말했으면, 제목이 그 회사를 이름으로 부르는 기사만 남긴다.
- 날짜를 말했으면 그 날짜에 나온 기사만 남긴다. 받은 한 쪽이 그 날짜까지 닿지 못했으면 그렇다고 알린다.
- 같은 제목은 한 번만 세고 한 번만 보여 준다.
- 새로 받은 기사에는 태그와 사건의 종류가 붙어 있지 않다. 그 조건으로는 거르지 않는다.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from kmec.collect.news import NewsItem, NewsSource
from kmec.collect.normalize import clean_news_title
from kmec.domain.document import Document, news_doc_id
from kmec.domain.news_query import DayRange
from kmec.domain.result_row import ResultRow
from kmec.domain.stocks import Stock
from kmec.domain.web_address import is_safe_web_address
from kmec.store.clock import KST

PAGES_PER_MESSAGE = 1          # 말 하나에 받는 쪽 수. 한 쪽이 요청 한 번이다
NO_STOCK_CODE = "000000"       # 종목을 말하지 않고 찾은 기사의 종목 코드 자리. 화면에는 나오지 않는다
NO_STOCK_NAME = "(종목 없이 찾음)"


@dataclass(frozen=True, slots=True)
class FreshNewsFound:
    """새로 받아 찾기가 돌려주는 것."""
    search_words: str                # 네이버에 물은 말
    stocks: tuple[Stock, ...]        # 말한 종목. 제목이 이 가운데 하나를 이름으로 부르는 기사만 남겼다
    days: DayRange | None            # 말한 날짜
    received: int                    # 네이버가 준 기사 수
    naming_stock: int                # 그 가운데 제목이 말한 종목을 이름으로 부르는 수. 종목을 말하지 않았으면 received와 같다
    found_count: int                 # 조건에 모두 맞는 제목 수 (같은 제목은 한 번. 보여 주지 않은 것도 센다)
    reached_first_day: bool          # 날짜를 말했을 때, 받은 것이 그 첫날까지 닿았는가. 닿지 못했으면 더 있을 수 있다
    rows: tuple[ResultRow, ...]      # 보여 줄 줄. 새 것부터


def _stock_named_in(title: str, stocks: Sequence[Stock]) -> Stock | None:
    return next((stock for stock in stocks if stock.is_named_in(title)), None)


def _row(item: NewsItem, title: str, stock: Stock | None) -> ResultRow:
    published = item.published_at.astimezone(KST)
    code, name = (stock.code, stock.name) if stock is not None else (NO_STOCK_CODE, NO_STOCK_NAME)
    document = Document(doc_id=news_doc_id(code, item.link), source="news", stock_code=code, corp_name=name,
                        title=title, pub_date=published.date(), pub_time=published.time(),
                        source_url=item.link if is_safe_web_address(item.link) else None)
    return ResultRow(document, is_company_named=stock is not None)


def find_fresh_news(source: NewsSource, search_words: str, stocks: Sequence[Stock], days: DayRange | None,
                    max_rows: int) -> FreshNewsFound:
    """네이버에 한 번 물어 받은 기사 제목에서, 종목과 날짜 조건에 맞는 것을 찾는다."""
    result = source.fetch_since(search_words, days.first if days is not None else date.min, PAGES_PER_MESSAGE)
    naming_stock = 0
    rows_by_title: dict[str, ResultRow] = {}     # 제목 → 그 제목의 가장 새 기사
    for item in result.items:
        title = clean_news_title(item.title)
        stock = _stock_named_in(title, stocks)
        if not title or (stocks and stock is None):
            continue
        naming_stock += 1
        if days is None or item.published_at.astimezone(KST).date() in days:
            rows_by_title.setdefault(title, _row(item, title, stock))
    return FreshNewsFound(search_words, tuple(stocks), days, len(result.items), naming_stock, len(rows_by_title),
                          result.reached_oldest_day, tuple(rows_by_title.values())[:max_rows])
