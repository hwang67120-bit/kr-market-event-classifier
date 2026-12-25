from datetime import date, datetime

import pytest

from fake_dart import API_KEY, FakeDart, FakeDartFile, corp_code_file, item
from kmec.collect.dart import (
    DartAuthError,
    CORP_CODE_URL,
    MAX_CORP_CODE_FILE_BYTES,
    DartClient,
    DartError,
    DartIncomplete,
    DartLimitExceeded,
    DartMaintenance,
    DartUnexpectedResponse,
)
from kmec.collect.http import HttpError, RequestBudget, RequestBudgetSpent, Throttle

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


# ── 기간의 공시를 새 것부터 받기 (물을 때 새로 받아 찾는 데 쓴다) ─────────────

NEXT_DAY = date(2026, 1, 3)


def recent_client(fake, *, page_count=100, budget=None, fetch_file=None):
    slept = []
    client = DartClient(API_KEY, throttle=Throttle(0), page_count=page_count, attempts=3, budget=budget,
                        fetch=fake, fetch_file=fetch_file, sleep=slept.append)
    return client, slept


def test_recent_filings_are_asked_newest_first_without_a_market():
    fake = FakeDart({(DAY, "Y"): filings(2)})
    client, _ = recent_client(fake, page_count=50)
    client.fetch_recent(DAY, NEXT_DAY)
    assert fake.calls == [{
        "crtfc_key": API_KEY,
        "bgn_de": "20260102", "end_de": "20260103",
        "sort": "date", "sort_mth": "desc",            # 새 것부터
        "page_no": "1", "page_count": "50",            # 시장(corp_cls)과 회사(corp_code)는 적지 않는다
    }]


def test_recent_filings_of_one_company_are_asked_by_its_corp_code():
    fake = FakeDart({(DAY, "Y"): filings(5), (NEXT_DAY, "K"): [item(NEXT_DAY, 3, "K")]})
    client, _ = recent_client(fake)
    result = client.fetch_recent(DAY, NEXT_DAY, corp_code="00000003")
    assert fake.calls[0]["corp_code"] == "00000003"
    assert [filing["rcept_no"] for filing in result.items] == ["20260103000003", "20260102000003"]
    assert (result.reported_total, result.pages_fetched, result.total_pages, result.complete) == (2, 1, 1, True)


def test_recent_filings_come_newest_first_across_days_and_markets():
    fake = FakeDart({(DAY, "Y"): filings(2), (NEXT_DAY, "K"): filings(2, NEXT_DAY, "K")})
    client, _ = recent_client(fake)
    result = client.fetch_recent(DAY, NEXT_DAY)
    assert [filing["rcept_no"] for filing in result.items] == [
        "20260103000002", "20260103000001", "20260102000002", "20260102000001"]


def test_recent_filings_outside_the_period_are_not_asked_for():
    fake = FakeDart({(DAY, "Y"): filings(2), (NEXT_DAY, "Y"): filings(3, NEXT_DAY)})
    client, _ = recent_client(fake)
    assert len(client.fetch_recent(NEXT_DAY, NEXT_DAY).items) == 3


def test_recent_filings_stop_at_the_page_limit_and_say_they_are_not_complete():
    fake = FakeDart({(DAY, "Y"): filings(250)})
    client, _ = recent_client(fake, page_count=100)
    result = client.fetch_recent(DAY, DAY, max_pages=2)
    assert [call["page_no"] for call in fake.calls] == ["1", "2"]
    assert (len(result.items), result.reported_total, result.pages_fetched, result.total_pages) == (200, 250, 2, 3)
    assert result.complete is False and client.requests_made == 2
    assert result.items[0]["rcept_no"] == "20260102000250" and result.items[-1]["rcept_no"] == "20260102000051"


@pytest.mark.parametrize("max_pages", [3, 4, 100])
def test_recent_filings_are_complete_when_the_page_limit_is_enough(max_pages):
    fake = FakeDart({(DAY, "Y"): filings(250)})
    client, _ = recent_client(fake, page_count=100)
    result = client.fetch_recent(DAY, DAY, max_pages=max_pages)
    assert (len(result.items), result.pages_fetched, result.complete, client.requests_made) == (250, 3, True, 3)


def test_one_page_is_fetched_unless_more_are_asked():
    fake = FakeDart({(DAY, "Y"): filings(250)})
    client, _ = recent_client(fake, page_count=100)
    assert client.fetch_recent(DAY, DAY).pages_fetched == 1


def test_a_period_without_filings_is_empty_and_complete():
    client, _ = recent_client(FakeDart())
    result = client.fetch_recent(DAY, NEXT_DAY, max_pages=5)
    assert (result.items, result.reported_total, result.pages_fetched, result.complete) == ((), 0, 1, True)
    assert client.requests_made == 1


def test_a_recent_filing_from_another_day_is_an_unexpected_response():
    fake = FakeDart()
    fake.scripted = [{"status": "000", "message": "정상", "page_no": 1, "page_count": 100, "total_count": 1,
                      "total_page": 1, "list": [item(date(2026, 1, 9), 1)]}]
    client, _ = recent_client(fake)
    with pytest.raises(DartUnexpectedResponse, match="다른 날의 공시"):
        client.fetch_recent(DAY, NEXT_DAY)


def test_a_filing_that_comes_on_two_pages_is_kept_once():
    """받는 사이에 새 공시가 올라오면 쪽이 밀려 같은 공시가 다음 쪽에 또 온다."""
    def page(number, numbers):
        return {"status": "000", "message": "정상", "page_no": number, "page_count": 2, "total_count": 4,
                "total_page": 2, "list": [item(DAY, n) for n in numbers]}
    fake = FakeDart()
    fake.scripted = [page(1, [4, 3]), page(2, [3, 2])]
    client, _ = recent_client(fake, page_count=2)
    result = client.fetch_recent(DAY, DAY, max_pages=2)
    assert [filing["rcept_no"][-1] for filing in result.items] == ["4", "3", "2"]


def test_the_period_shrinking_between_pages_stops_quietly():
    """첫 쪽은 세 쪽이라고 했는데 둘째 쪽에서 "없다"가 오면, 거기서 멈추고 다 받은 것으로 본다."""
    fake = FakeDart()
    fake.scripted = [{"status": "000", "message": "정상", "page_no": 1, "page_count": 1, "total_count": 3,
                      "total_page": 3, "list": [item(DAY, 3)]},
                     {"status": "013", "message": "조회된 데이타가 없습니다."}]
    client, _ = recent_client(fake, page_count=1)
    result = client.fetch_recent(DAY, DAY, max_pages=5)
    assert (len(result.items), result.pages_fetched, result.complete) == (1, 2, True)
    assert len(fake.calls) == 2


@pytest.mark.parametrize("first, last, corp_code, max_pages", [
    (NEXT_DAY, DAY, "", 1),                      # 첫날이 끝날보다 뒤
    ("2026-01-02", DAY, "", 1),
    (DAY, datetime(2026, 1, 3, 9), "", 1),
    (DAY, DAY, "1234567", 1),                    # 고유번호가 7자리
    (DAY, DAY, "0000000A", 1),
    (DAY, DAY, "", 0),
])
def test_recent_filings_are_not_asked_with_bad_arguments(first, last, corp_code, max_pages):
    fake = FakeDart()
    client, _ = recent_client(fake)
    with pytest.raises(ValueError):
        client.fetch_recent(first, last, corp_code=corp_code, max_pages=max_pages)
    assert fake.calls == [] and client.requests_made == 0


def test_recent_filings_stop_at_once_on_an_error_status():
    fake = FakeDart()
    fake.scripted = [error_response("020")]
    client, slept = recent_client(fake)
    with pytest.raises(DartLimitExceeded):
        client.fetch_recent(DAY, DAY)
    assert slept == [] and client.requests_made == 1


# ── 요청 수 상한 ──────────────────────────────────────────────────────────────

def test_the_request_limit_stops_before_the_request_that_would_break_it():
    fake = FakeDart({(DAY, "Y"): filings(250)})
    client, slept = recent_client(fake, page_count=100, budget=RequestBudget(2))
    with pytest.raises(RequestBudgetSpent):
        client.fetch_recent(DAY, DAY, max_pages=3)
    assert len(fake.calls) == 2 and client.requests_made == 2 and slept == []


def test_the_request_limit_is_shared_by_everything_one_client_asks():
    fake = FakeDart({(DAY, "Y"): filings(1)})
    file_source = FakeDartFile(corp_code_file(("00000001", "시험회사1", "000001")))
    client, _ = recent_client(fake, budget=RequestBudget(3), fetch_file=file_source)
    client.fetch_recent(DAY, DAY)
    client.fetch_day(DAY, "Y")
    client.fetch_corp_code_file()
    with pytest.raises(RequestBudgetSpent):
        client.fetch_recent(DAY, DAY)
    assert client.requests_made == 3


def test_without_a_limit_requests_are_only_counted():
    fake = FakeDart({(DAY, "Y"): filings(250)})
    client, _ = recent_client(fake, page_count=100)
    client.fetch_recent(DAY, DAY, max_pages=3)
    assert client.requests_made == 3


# ── 회사 고유번호 파일 받기 ───────────────────────────────────────────────────

ZIP_FILE = corp_code_file(("00000001", "시험회사1", "000001"))


def test_the_corp_code_file_is_received_unchanged_with_one_request():
    file_source = FakeDartFile(ZIP_FILE)
    client, slept = recent_client(FakeDart(), fetch_file=file_source)
    assert client.fetch_corp_code_file() == ZIP_FILE
    assert file_source.calls == [{"crtfc_key": API_KEY, "max_bytes": MAX_CORP_CODE_FILE_BYTES}]
    assert client.requests_made == 1 and slept == []
    assert CORP_CODE_URL == "https://opendart.fss.or.kr/api/corpCode.xml"


@pytest.mark.parametrize("status, expected", [
    ("010", DartAuthError), ("011", DartAuthError), ("020", DartLimitExceeded), ("800", DartMaintenance),
])
def test_an_error_answer_instead_of_the_file_becomes_the_matching_error(status, expected):
    body = f'<?xml version="1.0" encoding="UTF-8"?><result><status>{status}</status><message>x</message></result>'
    client, slept = recent_client(FakeDart(), fetch_file=FakeDartFile(body.encode("utf-8")))
    with pytest.raises(expected) as raised:
        client.fetch_corp_code_file()
    assert raised.value.status == status and API_KEY not in str(raised.value)
    assert slept == [] and client.requests_made == 1          # 다시 묻지 않는다


@pytest.mark.parametrize("body", [b"", b"<html>maintenance</html>", b"<result><status>777</status></result>"])
def test_an_answer_that_is_neither_the_file_nor_a_known_error_is_unexpected(body):
    client, _ = recent_client(FakeDart(), fetch_file=FakeDartFile(body))
    with pytest.raises(DartUnexpectedResponse, match="압축 파일이 아닙니다"):
        client.fetch_corp_code_file()


def test_a_passing_failure_while_receiving_the_file_is_retried():
    file_source = FakeDartFile(HttpError("연결 실패", retryable=True), ZIP_FILE)
    client, slept = recent_client(FakeDart(), fetch_file=file_source)
    assert client.fetch_corp_code_file() == ZIP_FILE
    assert len(file_source.calls) == 2 and len(slept) == 1 and client.requests_made == 2


def test_a_lasting_failure_while_receiving_the_file_is_not_retried():
    file_source = FakeDartFile(HttpError("응답 코드 404", status=404))
    client, slept = recent_client(FakeDart(), fetch_file=file_source)
    with pytest.raises(HttpError):
        client.fetch_corp_code_file()
    assert len(file_source.calls) == 1 and slept == []
