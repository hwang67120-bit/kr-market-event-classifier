from datetime import date, datetime

import pytest

from fake_dart import API_KEY, FakeDart, item
from kmec.collect.dart import (
    DartAuthError,
    DartClient,
    DartError,
    DartIncomplete,
    DartLimitExceeded,
    DartMaintenance,
    DartUnexpectedResponse,
)
from kmec.collect.http import HttpError, Throttle

DAY = date(2026, 1, 2)


def make_client(fake, page_count=100, attempts=3):
    slept = []
    client = DartClient(API_KEY, throttle=Throttle(0), page_count=page_count, attempts=attempts,
                        fetch=fake, sleep=slept.append)
    return client, slept


def filings(count, day=DAY, corp_cls="Y"):
    return [item(day, number, corp_cls) for number in range(1, count + 1)]


def error_response(status, message="오류"):
    return {"status": status, "message": message}


# ── 요청 ──────────────────────────────────────────────────────────────────────

def test_request_parameters_follow_the_guide():
    fake = FakeDart({(DAY, "K"): filings(1, corp_cls="K")})
    client, _ = make_client(fake, page_count=50)
    client.fetch_day(DAY, "K")
    assert fake.calls == [{
        "crtfc_key": API_KEY,
        "bgn_de": "20260102", "end_de": "20260102",   # 하루씩 받는다
        "corp_cls": "K",
        "sort": "date", "sort_mth": "asc",            # 새 공시가 뒤에 붙도록 오름차순
        "page_no": "1", "page_count": "50",
    }]


def test_one_page(tmp_path):
    fake = FakeDart({(DAY, "Y"): filings(3)})
    client, _ = make_client(fake)
    result = client.fetch_day(DAY, "Y")
    assert [i["rcept_no"] for i in result.items] == [
        "20260102000001", "20260102000002", "20260102000003"]
    assert result.reported_total == 3
    assert client.requests_made == 1


def test_all_pages_are_fetched_in_order():
    fake = FakeDart({(DAY, "Y"): filings(250)})
    client, _ = make_client(fake, page_count=100)
    result = client.fetch_day(DAY, "Y")
    assert len(result.items) == 250 == result.reported_total
    assert [call["page_no"] for call in fake.calls] == ["1", "2", "3"]
    assert client.requests_made == 3


def test_exact_multiple_of_page_size_needs_no_extra_request():
    fake = FakeDart({(DAY, "Y"): filings(200)})
    client, _ = make_client(fake, page_count=100)
    assert len(client.fetch_day(DAY, "Y").items) == 200
    assert client.requests_made == 2


def test_a_day_without_filings_is_empty_not_an_error():
    client, _ = make_client(FakeDart())
    result = client.fetch_day(DAY, "Y")
    assert result.items == () and result.reported_total == 0


def test_received_items_are_returned_unchanged():
    original = item(DAY, 7, report_nm="[기재정정]단일판매ㆍ공급계약체결")
    client, _ = make_client(FakeDart({(DAY, "Y"): [dict(original)]}))
    assert client.fetch_day(DAY, "Y").items == (original,)


@pytest.mark.parametrize("bad_day", ["2026-01-02", datetime(2026, 1, 2, 9), None])
def test_day_must_be_a_date(bad_day):
    client, _ = make_client(FakeDart())
    with pytest.raises(ValueError):
        client.fetch_day(bad_day, "Y")


# ── DART가 돌려주는 오류 ──────────────────────────────────────────────────────

@pytest.mark.parametrize("status, expected", [
    ("010", DartAuthError), ("011", DartAuthError), ("012", DartAuthError), ("901", DartAuthError),
    ("020", DartLimitExceeded),
    ("800", DartMaintenance),
    ("100", DartError), ("101", DartError), ("021", DartError),
    ("999", DartError),   # 문서에 없는 코드
    (None, DartError),    # 코드 자체가 없음
])
def test_error_statuses_stop_at_once_without_retry(status, expected):
    fake = FakeDart()
    fake.scripted = [error_response(status), error_response(status)]
    client, slept = make_client(fake)
    with pytest.raises(expected) as caught:
        client.fetch_day(DAY, "Y")
    assert len(fake.calls) == 1 and slept == []
    assert caught.value.retryable is False


def test_limit_exceeded_is_not_an_auth_error():
    """한도 초과와 키 문제는 대처가 다르므로 섞이면 안 된다."""
    assert not issubclass(DartLimitExceeded, DartAuthError)
    assert not issubclass(DartAuthError, DartLimitExceeded)


def test_undefined_error_900_is_retried_then_succeeds():
    fake = FakeDart({(DAY, "Y"): filings(2)})
    fake.scripted = [error_response("900"), error_response("900")]
    client, slept = make_client(fake, attempts=3)
    assert len(client.fetch_day(DAY, "Y").items) == 2
    assert client.requests_made == 3   # 다시 시도한 것도 요청 수에 든다
    assert slept == [2.0, 4.0]


def test_undefined_error_900_gives_up_after_all_attempts():
    fake = FakeDart()
    fake.scripted = [error_response("900")] * 3
    client, _ = make_client(fake, attempts=3)
    with pytest.raises(DartError) as caught:
        client.fetch_day(DAY, "Y")
    assert caught.value.status == "900" and client.requests_made == 3


def test_temporary_network_failure_is_retried():
    fake = FakeDart({(DAY, "Y"): filings(1)})
    fake.scripted = [HttpError("연결 실패", retryable=True)]
    client, slept = make_client(fake)
    assert len(client.fetch_day(DAY, "Y").items) == 1
    assert slept == [2.0]


def test_permanent_network_failure_is_not_retried():
    fake = FakeDart()
    fake.scripted = [HttpError("응답 코드 404", status=404)]
    client, slept = make_client(fake)
    with pytest.raises(HttpError):
        client.fetch_day(DAY, "Y")
    assert slept == []


# ── 응답이 이상할 때 ──────────────────────────────────────────────────────────

def ok_page(items, total_count=None, total_page=1):
    return {"status": "000", "message": "정상", "page_no": 1, "page_count": 100,
            "total_count": len(items) if total_count is None else total_count,
            "total_page": total_page, "list": items}


@pytest.mark.parametrize("response", [
    {"status": "000", "message": "정상"},                                   # 쪽 정보가 없음
    ok_page("목록이 아님", total_count=1),
    ok_page(["묶음이 아님"]),
    ok_page([{**item(DAY, 1), "rcept_no": "123"}]),                         # 접수번호가 짧음
    ok_page([{k: v for k, v in item(DAY, 1).items() if k != "rcept_no"}]),  # 접수번호가 없음
    ok_page([item(date(2026, 1, 3), 1)]),                                   # 물은 날과 다른 날
    ok_page([item(DAY, 1)], total_page=5000),                               # 터무니없는 쪽 수
    {**ok_page([item(DAY, 1)]), "total_count": "많음"},
])
def test_unexpected_response_shapes_are_refused(response):
    fake = FakeDart()
    fake.scripted = [response]
    client, _ = make_client(fake)
    with pytest.raises(DartUnexpectedResponse):
        client.fetch_day(DAY, "Y")


def test_fewer_items_than_reported_is_an_error():
    fake = FakeDart()
    fake.scripted = [ok_page([item(DAY, 1), item(DAY, 2)], total_count=3)]
    client, _ = make_client(fake)
    with pytest.raises(DartIncomplete):
        client.fetch_day(DAY, "Y")


def test_the_same_filing_on_two_pages_counts_once_and_is_detected():
    """쪽을 넘기는 사이 순서가 바뀌어 같은 것이 두 번 오고 하나가 빠진 경우."""
    fake = FakeDart()
    fake.scripted = [
        ok_page([item(DAY, 1), item(DAY, 2)], total_count=4, total_page=2),
        ok_page([item(DAY, 2), item(DAY, 3)], total_count=4, total_page=2),
    ]
    client, _ = make_client(fake)
    with pytest.raises(DartIncomplete):
        client.fetch_day(DAY, "Y")


def test_data_running_out_in_the_middle_is_an_error():
    fake = FakeDart()
    fake.scripted = [
        ok_page([item(DAY, 1)], total_count=2, total_page=2),
        {"status": "013", "message": "조회된 데이타가 없습니다."},
    ]
    client, _ = make_client(fake)
    with pytest.raises(DartIncomplete):
        client.fetch_day(DAY, "Y")


def test_a_filing_added_while_paging_is_picked_up():
    """받는 도중 새 공시가 접수돼 쪽 수가 늘어난 경우. 늘어난 쪽까지 받는다."""
    fake = FakeDart()
    fake.scripted = [
        ok_page([item(DAY, 1)], total_count=1, total_page=1) | {"total_page": 2, "total_count": 2},
        ok_page([item(DAY, 2)], total_count=3, total_page=3),
        ok_page([item(DAY, 3)], total_count=3, total_page=3),
    ]
    client, _ = make_client(fake)
    assert len(client.fetch_day(DAY, "Y").items) == 3


# ── 인증키가 새지 않는지 ──────────────────────────────────────────────────────

@pytest.mark.parametrize("key", ["", "   ", None])
def test_empty_key_is_rejected(key):
    with pytest.raises(ValueError):
        DartClient(key, throttle=Throttle(0))


def test_key_is_not_shown_by_the_client_or_its_errors():
    fake = FakeDart()
    fake.scripted = [error_response("010", "등록되지 않은 키입니다.")]
    client, _ = make_client(fake)
    assert API_KEY not in repr(client) and API_KEY not in str(client)
    with pytest.raises(DartAuthError) as caught:
        client.fetch_day(DAY, "Y")
    assert API_KEY not in str(caught.value) and API_KEY not in repr(caught.value)
    assert "등록되지 않은 키" in str(caught.value)   # DART가 준 설명은 남긴다


# ── 요청 간격 ─────────────────────────────────────────────────────────────────

def test_every_request_waits_for_the_throttle():
    waits = []

    class CountingThrottle(Throttle):
        def wait(self):
            waits.append(1)

    fake = FakeDart({(DAY, "Y"): filings(250)})
    fake.scripted = [error_response("900")]   # 다시 시도하는 요청도 간격을 지켜야 한다
    client = DartClient(API_KEY, throttle=CountingThrottle(0), fetch=fake, sleep=lambda s: None)
    client.fetch_day(DAY, "Y")
    assert len(waits) == client.requests_made == 4
