"""종목 연관성. 아래 제목과 회사 이름은 모두 지어낸 것이다."""
from dataclasses import replace
from datetime import date

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.relation import by_code, is_direct, relation_of, searched_stock
from kmec.domain.stocks import DIRECT, RELATION_NAMES, UNKNOWN, Stock

CAR = Stock("000001", "시험자동차", "시험차", lookalikes=("시험차증권",))
MAKER = Stock("000002", "시험전자", "시험전자")
LISTED = by_code([CAR, MAKER])


def news(title, stock=CAR, corp_name=None):
    return Document(doc_id=news_doc_id(stock.code, f"https://news.example.invalid/{title}"), source="news",
                    stock_code=stock.code, corp_name=corp_name or stock.name, title=title,
                    pub_date=date(2026, 1, 5))


def test_by_code_maps_each_stock_code_to_its_stock():
    assert LISTED == {"000001": CAR, "000002": MAKER}


@pytest.mark.parametrize("title", [
    "시험자동차, 주주총회 소집",              # 정식 이름
    "오늘 시험차가 공장을 열었다",            # 검색어, 조사가 붙음
    "시험차·시험차증권, 같은 날 주주총회",     # 비슷한 다른 이름과 함께
    "[단독] 시험차 임원 인사",
])
def test_a_title_naming_the_searched_stock_is_direct(title):
    assert relation_of(news(title), LISTED) == DIRECT
    assert is_direct(news(title), LISTED)


@pytest.mark.parametrize("title", [
    "코스피 상승 마감",
    "시험 차량 판매 증가",
    "시험전자, 공급계약 체결",          # 다른 회사 기사
    "시험차증권, 대표이사 선임",        # 비슷한 다른 이름만 있다
])
def test_a_title_not_naming_the_searched_stock_is_unknown(title):
    assert relation_of(news(title), LISTED) == UNKNOWN
    assert not is_direct(news(title), LISTED)


def test_the_relation_is_to_the_searched_stock_only():
    """같은 제목이라도, 그 제목이 부르는 종목의 검색으로 온 문서만 직접 관련이다."""
    title = "시험전자, 공급계약 체결"
    assert relation_of(news(title, stock=CAR), LISTED) == UNKNOWN
    assert relation_of(news(title, stock=MAKER), LISTED) == DIRECT


def test_aliases_in_the_stock_list_count_as_the_company_name():
    title = "시차, 공장 증설 결정"
    assert relation_of(news(title), LISTED) == UNKNOWN                    # 적어 두지 않으면 이름이 아니다
    with_alias = by_code([replace(CAR, aliases=("시차",)), MAKER])
    assert relation_of(news(title), with_alias) == DIRECT                 # 목록만 고치면 바로 달라진다
    assert relation_of(news(title, stock=MAKER), with_alias) == UNKNOWN   # 다른 종목의 줄인 이름은 쓰지 않는다


def test_a_stock_no_longer_listed_is_known_by_the_name_on_the_document():
    gone = Stock("000009", "시험중공업", "시험중공업")
    assert relation_of(news("시험중공업, 선박 수주", stock=gone), LISTED) == DIRECT
    assert relation_of(news("조선 업황 회복", stock=gone), LISTED) == UNKNOWN
    assert searched_stock(news("아무 제목", stock=gone), LISTED) == gone


def test_the_name_at_collection_time_still_counts_after_the_list_is_renamed():
    renamed = by_code([replace(CAR, name="새이름자동차", query="새이름차")])
    old_document = news("시험자동차, 신차 출시")                # 받을 때의 회사 이름은 "시험자동차"
    assert relation_of(old_document, renamed) == DIRECT
    assert relation_of(news("새이름차, 신차 출시"), renamed) == DIRECT
    assert searched_stock(news("아무 제목"), LISTED) is CAR     # 이름이 그대로면 목록의 종목을 그대로 쓴다


def test_every_relation_has_a_name_for_the_screen():
    assert RELATION_NAMES == {DIRECT: "직접 관련", UNKNOWN: "종목 미확인"}
