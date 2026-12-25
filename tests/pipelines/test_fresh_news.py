"""새로 받아 찾기: 네이버에 한 번 물어 받은 제목에서, 종목과 날짜 조건에 맞는 것만 남기는지.

인터넷을 쓰지 않는다. 아래 기사는 모두 지어낸 것이다.
"""
from datetime import date, datetime, time, timedelta, timezone

import pytest
from fake_naver import CLIENT_ID, CLIENT_SECRET, SEOUL, FakeNaver, article

from kmec.collect.http import RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.news import NaverNewsClient
from kmec.domain.news_query import DayRange
from kmec.domain.result_row import COMPANY_NOT_NAMED
from kmec.domain.stocks import Stock
from kmec.pipelines.fresh_news import NO_STOCK_CODE, PAGES_PER_MESSAGE, find_fresh_news

MAKER = Stock("000001", "가나다전자", "가나다", lookalikes=("가나다전자서비스",), aliases=("가전",))
YARD = Stock("000002", "라마바중공업", "라마바중공업")
NOON = datetime(2026, 1, 8, 12, 0, tzinfo=SEOUL)


def source(articles: list[dict], *, words: str = "가나다", limit: int = 5, page_size: int = 100):
    naver = FakeNaver({words: articles})
    client = NaverNewsClient(CLIENT_ID, CLIENT_SECRET, throttle=Throttle(0), budget=RequestBudget(limit),
                             page_size=page_size, fetch=naver, sleep=lambda seconds: None)
    return client, naver


def hours_ago(hours: int) -> datetime:
    return NOON - timedelta(hours=hours)


def test_one_message_costs_one_request():
    assert PAGES_PER_MESSAGE == 1


def test_naver_is_asked_once_with_the_search_words_for_the_newest_page():
    client, naver = source([article(1, NOON, "가나다, 새 공장 착공")])

    find_fresh_news(client, "가나다", (), None, 10)

    assert naver.calls == [{"query": "가나다", "display": "100", "start": "1", "sort": "date"}]
    assert client.requests_made == 1


def test_a_full_first_page_is_not_followed_by_a_second_request():
    client, naver = source([article(n, hours_ago(n), f"가나다 소식 {n}") for n in range(1, 8)], page_size=3)

    found = find_fresh_news(client, "가나다", (), None, 10)

    assert len(naver.calls) == 1
    assert (found.received, found.found_count) == (3, 3)


def test_a_received_title_is_cleaned_and_shown_with_its_date_and_address():
    client, _ = source([article(7, datetime(2026, 1, 7, 15, 30, tzinfo=timezone.utc),
                                "<b>가나다</b>, &quot;새 공장&quot;   착공")])

    found = find_fresh_news(client, "가나다", (), None, 10)

    document = found.rows[0].document
    assert document.title == "가나다, \"새 공장\" 착공"
    assert (document.pub_date, document.pub_time) == (date(2026, 1, 8), time(0, 30))    # 한국 시간으로 적는다
    assert document.source_url == "https://news.example.invalid/read/7"
    assert document.source == "news"


def test_without_a_stock_no_company_name_is_shown():
    client, _ = source([article(1, NOON, "가나다, 새 공장 착공")])

    found = find_fresh_news(client, "가나다", (), None, 10)

    row = found.rows[0]
    assert (row.is_company_named, row.company, row.document.stock_code) == (False, COMPANY_NOT_NAMED, NO_STOCK_CODE)
    assert (found.received, found.naming_stock, found.found_count) == (1, 1, 1)
    assert (row.classification, row.tags) == (None, None)       # 새로 받은 기사에는 분류와 태그가 없다


def test_with_a_stock_only_titles_naming_it_are_kept():
    client, _ = source([article(1, hours_ago(1), "가나다전자, 새 공장 착공"),
                        article(2, hours_ago(2), "가전, 분기 실적 발표"),                  # 줄인 이름
                        article(3, hours_ago(3), "반도체 업계 전반에 훈풍"),               # 회사 이름이 없다
                        article(4, hours_ago(4), "가나다전자서비스, 수리점 확대")])        # 비슷한 다른 이름

    found = find_fresh_news(client, "가나다", (MAKER,), None, 10)

    assert [row.document.title for row in found.rows] == ["가나다전자, 새 공장 착공", "가전, 분기 실적 발표"]
    assert all(row.is_company_named and row.company == "가나다전자" for row in found.rows)
    assert {row.document.stock_code for row in found.rows} == {"000001"}
    assert (found.received, found.naming_stock, found.found_count) == (4, 2, 2)


def test_with_two_stocks_a_title_is_given_to_the_one_it_names():
    client, _ = source([article(1, hours_ago(1), "라마바중공업, 컨테이너선 수주"),
                        article(2, hours_ago(2), "가나다전자, 새 공장 착공")])

    found = find_fresh_news(client, "가나다", (MAKER, YARD), None, 10)

    assert [row.company for row in found.rows] == ["라마바중공업", "가나다전자"]


def test_with_days_only_news_of_those_days_are_kept():
    client, _ = source([article(1, datetime(2026, 1, 9, 9, 0, tzinfo=SEOUL), "가나다 소식 9일"),
                        article(2, datetime(2026, 1, 8, 9, 0, tzinfo=SEOUL), "가나다 소식 8일"),
                        article(3, datetime(2026, 1, 7, 9, 0, tzinfo=SEOUL), "가나다 소식 7일"),
                        article(4, datetime(2026, 1, 6, 9, 0, tzinfo=SEOUL), "가나다 소식 6일")])
    days = DayRange(date(2026, 1, 7), date(2026, 1, 8), said="")

    found = find_fresh_news(client, "가나다", (), days, 10)

    assert [row.document.title for row in found.rows] == ["가나다 소식 8일", "가나다 소식 7일"]
    assert (found.received, found.found_count, found.reached_first_day) == (3, 2, True)   # 6일 기사는 받는 쪽이 버린다
    assert found.days == days


def test_the_day_of_an_article_is_its_day_in_korea():
    """세계 표준시로 7일 밤 11시는 한국의 8일 아침 8시다."""
    client, _ = source([article(1, datetime(2026, 1, 7, 23, 0, tzinfo=timezone.utc), "가나다 소식 한국의 8일"),
                        article(2, datetime(2026, 1, 7, 12, 0, tzinfo=timezone.utc), "가나다 소식 한국의 7일")])

    found = find_fresh_news(client, "가나다", (), DayRange(date(2026, 1, 8), date(2026, 1, 8), said=""), 10)

    assert [row.document.title for row in found.rows] == ["가나다 소식 한국의 8일"]


def test_it_says_when_the_page_did_not_reach_the_first_day():
    client, _ = source([article(n, hours_ago(n), f"가나다 소식 {n}") for n in range(1, 8)], page_size=3)

    found = find_fresh_news(client, "가나다", (), DayRange(date(2026, 1, 1), date(2026, 1, 1), said=""), 10)

    assert (found.received, found.found_count, found.reached_first_day) == (3, 0, False)


def test_the_same_title_is_counted_and_shown_once_as_its_newest_article():
    client, _ = source([article(1, hours_ago(1), "가나다, 새 공장 착공"),
                        article(2, hours_ago(2), "가나다, 새 공장 착공"),
                        article(3, hours_ago(3), "가나다, 분기 실적 발표")])

    found = find_fresh_news(client, "가나다", (), None, 10)

    assert [row.document.source_url for row in found.rows] == ["https://news.example.invalid/read/1",
                                                               "https://news.example.invalid/read/3"]
    assert (found.received, found.found_count) == (3, 2)


def test_only_so_many_rows_are_shown_but_all_are_counted():
    client, _ = source([article(n, hours_ago(n), f"가나다 소식 {n}") for n in range(1, 6)])

    found = find_fresh_news(client, "가나다", (), None, 2)

    assert [row.document.title for row in found.rows] == ["가나다 소식 1", "가나다 소식 2"]
    assert found.found_count == 5


def test_a_title_that_is_empty_after_cleaning_is_left_out():
    client, _ = source([article(1, NOON, "<b></b>"), article(2, NOON, "가나다, 새 공장 착공")])

    found = find_fresh_news(client, "가나다", (), None, 10)

    assert (found.received, found.naming_stock, found.found_count) == (2, 1, 1)


def test_an_address_that_is_not_safe_to_open_is_not_shown():
    unsafe = {**article(1, NOON, "가나다, 새 공장 착공"), "link": "javascript:alert(1)"}
    client, _ = source([unsafe])

    assert find_fresh_news(client, "가나다", (), None, 10).rows[0].document.source_url is None


def test_nothing_found_is_reported_as_zero():
    client, _ = source([])

    found = find_fresh_news(client, "가나다", (MAKER,), None, 10)

    assert (found.search_words, found.stocks, found.received, found.naming_stock, found.found_count, found.rows) == \
        ("가나다", (MAKER,), 0, 0, 0, ())


def test_no_request_is_sent_past_the_request_limit():
    client, naver = source([article(1, NOON, "가나다, 새 공장 착공")], limit=1)
    find_fresh_news(client, "가나다", (), None, 10)

    with pytest.raises(RequestBudgetSpent):
        find_fresh_news(client, "가나다", (), None, 10)

    assert len(naver.calls) == 1
