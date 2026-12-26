"""지수의 하루 값 받기. 인터넷을 쓰지 않는다. 지수 자료는 가짜가 대신한다. 값은 모두 지어낸 것이다."""
import json
from datetime import date, datetime
from decimal import Decimal

import pytest
from fake_market_index import SERVICE_KEY, FakeMarketIndex, index_day, item, page_body, refusal, weekdays

from kmec.collect.http import HttpError, RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.market_index import (
    INDEX_URL,
    MarketIndexClient,
    MarketIndexError,
    MarketIndexKeyRefused,
    MarketIndexLimitExceeded,
    MarketIndexUnexpectedResponse,
)

KOSPI, KOSDAQ = "코스피", "코스닥"
FIRST, LAST = date(2026, 12, 21), date(2026, 12, 23)
DAYS = [index_day(KOSPI, date(2026, 12, 18), "5000.00"),
        index_day(KOSPI, date(2026, 12, 21), "5100.00", opening="5050.10", high="5120.30", low="5040.20",
                  volume=166544000, traded_value=10979400000000),
        index_day(KOSPI, date(2026, 12, 22), "5200.45"),
        index_day(KOSPI, date(2026, 12, 23), "5223.44"),
        index_day(KOSPI, date(2026, 12, 24), "5246.43"),
        index_day(KOSDAQ, date(2026, 12, 22), "737.23")]


def client_for(fake, *, rows_per_page=500, attempts=3, budget=None):
    slept = []
    client = MarketIndexClient(SERVICE_KEY, throttle=Throttle(0), rows_per_page=rows_per_page, attempts=attempts,
                               budget=budget, fetch=fake, sleep=slept.append)
    return client, slept


# ── 묻는 것 ───────────────────────────────────────────────────────────────────

def test_the_days_of_one_index_in_the_period_come_oldest_first():
    fake = FakeMarketIndex(DAYS)
    client, _ = client_for(fake)
    days = client.fetch_days(KOSPI, FIRST, LAST)
    assert [(day.name, day.day, day.close) for day in days] == [
        (KOSPI, date(2026, 12, 21), Decimal("5100.00")), (KOSPI, date(2026, 12, 22), Decimal("5200.45")),
        (KOSPI, date(2026, 12, 23), Decimal("5223.44"))]
    assert client.requests_made == 1


def test_every_value_of_a_row_is_read():
    client, _ = client_for(FakeMarketIndex(DAYS))
    assert client.fetch_days(KOSPI, FIRST, FIRST) == (DAYS[1],)


def test_the_request_names_the_index_and_asks_one_day_past_the_last_day():
    """자료의 끝날은 "작은" 날이라 들어가지 않는다. 그래서 하루를 더해 보낸다."""
    fake = FakeMarketIndex(DAYS)
    client, _ = client_for(fake, rows_per_page=300)
    client.fetch_days(KOSPI, FIRST, date(2026, 12, 31))
    assert fake.calls == [{"serviceKey": SERVICE_KEY, "resultType": "json", "numOfRows": "300", "pageNo": "1",
                           "idxNm": KOSPI, "beginBasDt": "20261221", "endBasDt": "20270101"}]


def test_a_period_without_days_is_empty():
    client, _ = client_for(FakeMarketIndex(DAYS))
    assert client.fetch_days(KOSPI, date(2026, 12, 19), date(2026, 12, 20)) == ()
    assert client.fetch_days("없는지수", FIRST, LAST) == ()


@pytest.mark.parametrize("items", [None, "", {}, {"item": []}])
def test_every_shape_of_no_rows_is_read_as_none(items):
    fake = FakeMarketIndex()
    fake.scripted = [json.dumps({"response": {"header": {"resultCode": "00"},
                                              "body": {"totalCount": 0, "items": items}}}).encode("utf-8")]
    client, _ = client_for(fake)
    assert client.fetch_days(KOSPI, FIRST, LAST) == ()


def test_numbers_that_come_as_numbers_are_read_too():
    row = item(DAYS[1]) | {"clpr": 5100.0, "mkp": 5050.1, "hipr": 5120.3, "lopr": 5040.2,
                           "trqu": 166544000, "trPrc": 10979400000000.0}
    fake = FakeMarketIndex()
    fake.scripted = [page_body([row], 1)]
    client, _ = client_for(fake)
    assert client.fetch_days(KOSPI, FIRST, FIRST) == (DAYS[1],)


# ── 여러 쪽 ───────────────────────────────────────────────────────────────────

def test_more_pages_are_asked_until_every_day_has_come():
    days = weekdays(KOSPI, date(2026, 12, 1), date(2026, 12, 11))          # 평일 9일
    fake = FakeMarketIndex(days)
    client, _ = client_for(fake, rows_per_page=4)
    assert client.fetch_days(KOSPI, date(2026, 12, 1), date(2026, 12, 11)) == tuple(days)
    assert [call["pageNo"] for call in fake.calls] == ["1", "2", "3"] and client.requests_made == 3


def test_no_page_is_asked_after_the_last_one():
    days = weekdays(KOSPI, date(2026, 12, 1), date(2026, 12, 10))          # 평일 8일 = 꼭 두 쪽
    fake = FakeMarketIndex(days)
    client, _ = client_for(fake, rows_per_page=4)
    assert len(client.fetch_days(KOSPI, date(2026, 12, 1), date(2026, 12, 10))) == 8
    assert len(fake.calls) == 2


def test_an_empty_page_ends_the_asking_even_when_more_were_promised():
    fake = FakeMarketIndex()
    fake.scripted = [page_body([item(DAYS[3])], 9, rows=1), page_body([], 9, page=2, rows=1)]
    client, _ = client_for(fake, rows_per_page=1)
    assert client.fetch_days(KOSPI, FIRST, LAST) == (DAYS[3],) and len(fake.calls) == 2


def test_pages_without_end_are_an_unexpected_response():
    class Endless:
        calls = 0

        def __call__(self, url, params, timeout):
            self.calls += 1
            day = index_day(KOSPI, date(2020, 1, 1 + self.calls), "100.00")
            return page_body([item(day)], 10_000, page=self.calls, rows=1)

    endless = Endless()
    client, _ = client_for(endless, rows_per_page=1)
    with pytest.raises(MarketIndexUnexpectedResponse, match="20쪽을 넘습니다"):
        client.fetch_days(KOSPI, date(2020, 1, 1), date(2020, 1, 31))
    assert endless.calls == 20


def test_a_day_that_comes_twice_with_the_same_values_is_kept_once():
    fake = FakeMarketIndex()
    fake.scripted = [page_body([item(DAYS[3]), item(DAYS[2])], 3, rows=2),
                     page_body([item(DAYS[2]), item(DAYS[1])], 3, page=2, rows=2)]
    client, _ = client_for(fake, rows_per_page=2)
    assert client.fetch_days(KOSPI, FIRST, LAST) == (DAYS[1], DAYS[2], DAYS[3])


# ── 이상한 답 ─────────────────────────────────────────────────────────────────

def test_a_day_that_comes_twice_with_other_values_is_an_unexpected_response():
    other = item(DAYS[2]) | {"clpr": "5200.46", "hipr": "5200.46"}
    fake = FakeMarketIndex()
    fake.scripted = [page_body([item(DAYS[2]), other], 2)]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexUnexpectedResponse, match="서로 다르게 두 번"):
        client.fetch_days(KOSPI, FIRST, LAST)


@pytest.mark.parametrize("wrong", [DAYS[0], DAYS[4], DAYS[5]])
def test_a_row_of_another_day_or_another_index_is_an_unexpected_response(wrong):
    fake = FakeMarketIndex()
    fake.scripted = [page_body([item(wrong)], 1)]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexUnexpectedResponse, match="다른 것이 왔습니다"):
        client.fetch_days(KOSPI, FIRST, LAST)


@pytest.mark.parametrize("change", [
    {"clpr": "많이"}, {"clpr": ""}, {"clpr": None}, {"basDt": "2026-12-22"}, {"basDt": "20261322"},
    {"trqu": "1.5"}, {"trPrc": "많이"}, {"hipr": "1.00"},     # 고가가 종가보다 낮다
    {"clpr": "0"}, {"lopr": "NaN"},
])
def test_a_row_that_cannot_be_read_is_an_unexpected_response(change):
    fake = FakeMarketIndex()
    fake.scripted = [page_body([item(DAYS[2]) | change], 1)]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexUnexpectedResponse, match="줄을 읽을 수 없습니다"):
        client.fetch_days(KOSPI, FIRST, LAST)


@pytest.mark.parametrize("missing", ["basDt", "idxNm", "clpr", "mkp", "hipr", "lopr", "trqu", "trPrc"])
def test_a_row_without_one_of_its_values_is_an_unexpected_response(missing):
    row = item(DAYS[2])
    del row[missing]
    fake = FakeMarketIndex()
    fake.scripted = [page_body([row], 1)]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexUnexpectedResponse, match="줄을 읽을 수 없습니다"):
        client.fetch_days(KOSPI, FIRST, LAST)


@pytest.mark.parametrize("body", [
    b"<html>not json</html>", b"[]", b"{}", b'{"response": {}}', b'{"response": {"header": {}}}',
    b'{"response": {"header": {"resultCode": "00"}}}', b'{"response": "x"}', b"\xff\xfe",
])
def test_an_answer_that_is_not_the_described_shape_is_an_unexpected_response(body):
    fake = FakeMarketIndex()
    fake.scripted = [body]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexUnexpectedResponse, match="답을 읽을 수 없습니다"):
        client.fetch_days(KOSPI, FIRST, LAST)


@pytest.mark.parametrize("page", [
    {"totalCount": "3", "items": {"item": []}}, {"totalCount": True, "items": {"item": []}},
    {"totalCount": -1, "items": {"item": []}}, {"items": {"item": []}},
    {"totalCount": 1, "items": {"item": "x"}}, {"totalCount": 1, "items": {"item": ["x"]}},
    {"totalCount": 1, "items": [1]}, "x",
])
def test_a_page_with_a_wrong_total_or_wrong_rows_is_an_unexpected_response(page):
    fake = FakeMarketIndex()
    fake.scripted = [json.dumps({"response": {"header": {"resultCode": "00"}, "body": page}}).encode("utf-8")]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexUnexpectedResponse, match="총 건수나 줄의 모양"):
        client.fetch_days(KOSPI, FIRST, LAST)


def test_a_result_code_that_is_not_ok_is_an_error_with_its_code_and_words():
    fake = FakeMarketIndex()
    fake.scripted = [json.dumps({"response": {"header": {"resultCode": "99", "resultMsg": "지어낸 오류"}}}).encode()]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexError, match="결과 코드 99: 지어낸 오류") as caught:
        client.fetch_days(KOSPI, FIRST, LAST)
    assert caught.value.code == "99" and type(caught.value) is MarketIndexError


# ── 인증키를 받아 주지 않을 때 ────────────────────────────────────────────────

@pytest.mark.parametrize("code, kind, said", [
    ("30", MarketIndexKeyRefused, "활용신청"), ("20", MarketIndexKeyRefused, "접근이 거부"),
    ("31", MarketIndexKeyRefused, "기간이 끝났습니다"), ("32", MarketIndexKeyRefused, "등록되지 않은 IP"),
    ("22", MarketIndexLimitExceeded, "한도를 넘었습니다"), ("12", MarketIndexError, "없거나 폐기"),
    ("99", MarketIndexError, "오류를 돌려줬습니다"),
])
def test_the_error_code_in_a_refusal_says_what_went_wrong(code, kind, said):
    fake = FakeMarketIndex()
    fake.scripted = [refusal(code)]
    client, slept = client_for(fake)
    with pytest.raises(MarketIndexError, match=said) as caught:
        client.fetch_days(KOSPI, FIRST, LAST)
    assert type(caught.value) is kind and caught.value.code == code and f"오류 코드 {code}" in str(caught.value)
    assert client.requests_made == 1 and slept == []          # 다시 시도하지 않는다
    assert caught.value.__cause__ is None and caught.value.__context__ is None   # 원래 오류를 딸려 보내지 않는다


def test_an_error_code_that_comes_with_an_ok_status_is_a_refusal_too():
    fake = FakeMarketIndex()
    fake.scripted = [refusal("30").body]
    client, _ = client_for(fake)
    with pytest.raises(MarketIndexKeyRefused):
        client.fetch_days(KOSPI, FIRST, LAST)


def test_an_error_code_written_as_xml_is_read_too():
    xml = "<OpenAPI_ServiceResponse><cmmMsgHeader><returnReasonCode>22</returnReasonCode></cmmMsgHeader>"
    fake = FakeMarketIndex()
    fake.scripted = [HttpError("응답 코드 429", status=429, retryable=True, body=xml.encode("utf-8"))]
    client, slept = client_for(fake)
    with pytest.raises(MarketIndexLimitExceeded):
        client.fetch_days(KOSPI, FIRST, LAST)
    assert slept == []


def test_the_service_key_is_not_in_any_error():
    for outcome in (refusal("30"), HttpError("연결 실패"), b"not json"):
        fake = FakeMarketIndex()
        fake.scripted = [outcome]
        client, _ = client_for(fake, attempts=1)
        with pytest.raises((MarketIndexError, HttpError)) as caught:
            client.fetch_days(KOSPI, FIRST, LAST)
        assert SERVICE_KEY not in str(caught.value) and SERVICE_KEY not in repr(caught.value)


# ── 다시 시도, 요청 수 상한 ───────────────────────────────────────────────────

def test_a_failure_worth_retrying_is_tried_again_after_a_wait():
    fake = FakeMarketIndex(DAYS)
    fake.scripted = [HttpError("연결 실패", retryable=True), HttpError("응답 코드 503", status=503, retryable=True)]
    client, slept = client_for(fake)
    assert len(client.fetch_days(KOSPI, FIRST, LAST)) == 3
    assert client.requests_made == 3 and slept == [2.0, 4.0]


def test_a_failure_not_worth_retrying_is_raised_at_once():
    fake = FakeMarketIndex(DAYS)
    fake.scripted = [HttpError("응답 코드 404", status=404)]
    client, slept = client_for(fake)
    with pytest.raises(HttpError, match="404"):
        client.fetch_days(KOSPI, FIRST, LAST)
    assert client.requests_made == 1 and slept == []


def test_only_so_many_attempts_are_made():
    fake = FakeMarketIndex(DAYS)
    fake.scripted = [HttpError("연결 실패", retryable=True)] * 2
    client, _ = client_for(fake, attempts=2)
    with pytest.raises(HttpError):
        client.fetch_days(KOSPI, FIRST, LAST)
    assert client.requests_made == 2


def test_no_request_goes_out_past_the_request_limit():
    fake = FakeMarketIndex(DAYS)
    budget = RequestBudget(2)
    client, _ = client_for(fake, budget=budget)
    client.fetch_days(KOSPI, FIRST, LAST)
    client.fetch_days(KOSDAQ, FIRST, LAST)
    with pytest.raises(RequestBudgetSpent):
        client.fetch_days(KOSPI, FIRST, LAST)
    assert len(fake.calls) == 2 and client.requests_made == 2 and budget.spent == 2


def test_retries_count_against_the_request_limit():
    fake = FakeMarketIndex(DAYS)
    fake.scripted = [HttpError("연결 실패", retryable=True)] * 5
    client, _ = client_for(fake, budget=RequestBudget(2))
    with pytest.raises(RequestBudgetSpent):
        client.fetch_days(KOSPI, FIRST, LAST)
    assert len(fake.calls) == 2


def test_requests_keep_the_interval():
    waits = []

    class Waiting:
        def wait(self):
            waits.append(len(fake.calls))

    fake = FakeMarketIndex(weekdays(KOSPI, date(2026, 12, 1), date(2026, 12, 11)))
    client = MarketIndexClient(SERVICE_KEY, throttle=Waiting(), rows_per_page=4, fetch=fake)
    client.fetch_days(KOSPI, date(2026, 12, 1), date(2026, 12, 11))
    assert waits == [0, 1, 2]           # 요청마다, 보내기 전에 기다린다


# ── 받지 않는 인자 ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, first, last", [
    (KOSPI, LAST, FIRST), (KOSPI, "2026-12-21", LAST), (KOSPI, FIRST, datetime(2026, 12, 23, 9)),
    ("", FIRST, LAST), ("  ", FIRST, LAST),
])
def test_bad_arguments_are_refused_before_asking(name, first, last):
    fake = FakeMarketIndex(DAYS)
    client, _ = client_for(fake)
    with pytest.raises(ValueError):
        client.fetch_days(name, first, last)
    assert fake.calls == []


@pytest.mark.parametrize("key", ["", "   ", None])
def test_an_empty_service_key_is_refused(key):
    with pytest.raises(ValueError, match="인증키"):
        MarketIndexClient(key, throttle=Throttle(0))


def test_a_page_size_below_one_is_refused():
    with pytest.raises(ValueError, match="줄 수"):
        MarketIndexClient(SERVICE_KEY, throttle=Throttle(0), rows_per_page=0)


def test_the_first_and_last_day_may_be_the_same_day():
    client, _ = client_for(FakeMarketIndex(DAYS))
    assert [day.day for day in client.fetch_days(KOSPI, LAST, LAST)] == [LAST]


def test_the_address_is_the_one_in_the_description():
    assert INDEX_URL == "https://apis.data.go.kr/1160100/GetMarketIndexInfoService_V3/getStockMarketIndex_V3"
