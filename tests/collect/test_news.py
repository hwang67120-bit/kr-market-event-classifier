from datetime import date, datetime, timedelta, timezone

import pytest

from fake_naver import CLIENT_ID, CLIENT_SECRET, SEOUL, FakeNaver, article, articles_from
from kmec.collect.http import HttpError, RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.news import (
    ID_HEADER,
    SECRET_HEADER,
    NaverAuthError,
    NaverLimitExceeded,
    NaverNewsClient,
    NaverUnexpectedResponse,
)

QUERY = "시험회사"
NOON = datetime(2026, 1, 5, 12, 0, tzinfo=SEOUL)   # 2026-01-05 한국 시간 낮 12시
TODAY, YESTERDAY = date(2026, 1, 5), date(2026, 1, 4)


def make_client(fake, page_size=100, attempts=3, request_limit=1000):
    slept = []
    client = NaverNewsClient(CLIENT_ID, CLIENT_SECRET, throttle=Throttle(0),
                             budget=RequestBudget(request_limit), page_size=page_size,
                             attempts=attempts, fetch=fake, sleep=slept.append)
    return client, slept


def numbers(result):
    """받은 기사들의 번호 (가짜 기사의 주소 끝에 번호가 있다)."""
    return [int(item.link.rsplit("/", 1)[1]) for item in result.items]


# ── 요청 ──────────────────────────────────────────────────────────────────────

def test_request_follows_the_guide():
    fake = FakeNaver({QUERY: articles_from(NOON, 1)})
    client, _ = make_client(fake, page_size=50)
    client.fetch_since(QUERY, TODAY, max_pages=1)
    assert fake.calls == [{"query": QUERY, "display": "50", "start": "1", "sort": "date"}]   # 새 기사가 먼저


def test_the_secret_goes_in_the_headers_and_never_in_the_address():
    fake = FakeNaver({QUERY: articles_from(NOON, 1)})
    client, _ = make_client(fake)
    client.fetch_since(QUERY, TODAY, max_pages=1)
    assert fake.headers == [{ID_HEADER: CLIENT_ID, SECRET_HEADER: CLIENT_SECRET}]
    assert CLIENT_SECRET not in str(fake.calls) and CLIENT_ID not in str(fake.calls)


@pytest.mark.parametrize("client_id, client_secret", [("", CLIENT_SECRET), (CLIENT_ID, "  "), (None, CLIENT_SECRET)])
def test_empty_credentials_are_refused(client_id, client_secret):
    with pytest.raises(ValueError):
        NaverNewsClient(client_id, client_secret, throttle=Throttle(0), budget=RequestBudget(1))


def test_the_client_never_shows_its_credentials():
    client, _ = make_client(FakeNaver())
    assert CLIENT_SECRET not in repr(client) and CLIENT_ID not in repr(client)


@pytest.mark.parametrize("query", ["", "   ", None])
def test_an_empty_query_is_refused_before_any_request(query):
    fake = FakeNaver()
    client, _ = make_client(fake)
    with pytest.raises(ValueError):
        client.fetch_since(query, TODAY, max_pages=1)
    assert fake.calls == []


# ── 기사 읽기 ─────────────────────────────────────────────────────────────────

def test_an_article_keeps_title_links_and_time_but_not_the_summary():
    fake = FakeNaver({QUERY: [article(7, NOON, title="<b>시험회사</b>, &quot;새 공장&quot; 짓는다")]})
    client, _ = make_client(fake)
    (item,) = client.fetch_since(QUERY, TODAY, max_pages=1).items
    assert item.title == "<b>시험회사</b>, &quot;새 공장&quot; 짓는다"     # 받은 그대로. 떼는 일은 정제에서 한다
    assert item.link == "https://news.example.invalid/read/7"
    assert item.original_link == "https://press.example.invalid/articles/7"
    assert item.published_at == NOON and item.published_at.tzinfo is not None
    assert not hasattr(item, "description")


def test_the_day_of_an_article_is_the_korean_day():
    just_after_midnight = datetime(2026, 1, 5, 0, 30, tzinfo=SEOUL)   # UTC로는 아직 1월 4일
    as_utc = just_after_midnight.astimezone(timezone.utc)
    fake = FakeNaver({QUERY: [article(1, as_utc)]})
    client, _ = make_client(fake)
    (item,) = client.fetch_since(QUERY, TODAY, max_pages=1).items
    assert as_utc.date() == YESTERDAY and item.published_day == TODAY


def test_no_articles_is_an_empty_complete_result():
    fake = FakeNaver()
    client, _ = make_client(fake)
    result = client.fetch_since(QUERY, TODAY, max_pages=3)
    assert result.items == () and result.reached_oldest_day is True
    assert client.requests_made == 1


# ── 쪽 넘김 ───────────────────────────────────────────────────────────────────

def test_pages_are_fetched_until_an_older_article_appears():
    """10분마다 한 건씩 250건: 낮 12시부터 거슬러 올라가면 73번째 기사부터 어제 것이다."""
    fake = FakeNaver({QUERY: articles_from(NOON, 250)})
    client, _ = make_client(fake, page_size=50)
    result = client.fetch_since(QUERY, TODAY, max_pages=10)
    assert numbers(result) == list(range(1, 74))            # 오늘 0시 정각의 기사(73번)까지
    assert all(item.published_day == TODAY for item in result.items)
    assert [call["start"] for call in fake.calls] == ["1", "51"]   # 둘째 쪽에서 어제 기사를 보고 멈춘다
    assert result.reached_oldest_day is True


def test_the_page_limit_cuts_the_result_short():
    fake = FakeNaver({QUERY: articles_from(NOON, 60, minutes_apart=1)})   # 모두 오늘 기사
    client, _ = make_client(fake, page_size=10)
    result = client.fetch_since(QUERY, TODAY, max_pages=3)
    assert numbers(result) == list(range(1, 31))
    assert result.reached_oldest_day is False       # 첫날까지 다 받지 못했다
    assert client.requests_made == 3


def test_naver_gives_only_the_first_thousand_results():
    fake = FakeNaver({QUERY: articles_from(NOON, 1200, minutes_apart=0)})   # 1,200건 모두 같은 시각
    client, _ = make_client(fake, page_size=100)
    result = client.fetch_since(QUERY, TODAY, max_pages=50)
    assert [call["start"] for call in fake.calls] == [str(1 + 100 * n) for n in range(10)]   # 1 ~ 901
    assert len(result.items) == 1000 and result.reached_oldest_day is False


def test_a_short_last_page_ends_the_result():
    fake = FakeNaver({QUERY: articles_from(NOON, 25, minutes_apart=1)})
    client, _ = make_client(fake, page_size=10)
    result = client.fetch_since(QUERY, TODAY, max_pages=10)
    assert len(result.items) == 25 and result.reached_oldest_day is True
    assert client.requests_made == 3


def test_an_exact_multiple_of_the_page_size_needs_no_extra_request():
    fake = FakeNaver({QUERY: articles_from(NOON, 20, minutes_apart=1)})
    client, _ = make_client(fake, page_size=10)
    result = client.fetch_since(QUERY, TODAY, max_pages=10)
    assert len(result.items) == 20 and result.reached_oldest_day is True
    assert client.requests_made == 2


# ── 오류 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("status, expected", [(401, NaverAuthError), (403, NaverAuthError),
                                               (429, NaverLimitExceeded)])
def test_auth_and_limit_errors_are_not_retried(status, expected):
    fake = FakeNaver()
    fake.scripted = [HttpError("응답 코드", status=status, retryable=status == 429)]
    client, slept = make_client(fake)
    with pytest.raises(expected) as caught:
        client.fetch_since(QUERY, TODAY, max_pages=1)
    assert caught.value.status == status
    assert client.requests_made == 1 and slept == []     # 한도를 넘었을 때 다시 물으면 요청만 더 쓴다


def test_a_temporary_failure_is_retried():
    fake = FakeNaver({QUERY: articles_from(NOON, 2)})
    fake.scripted = [HttpError("서버 오류", status=503, retryable=True)]
    client, slept = make_client(fake)
    assert len(client.fetch_since(QUERY, TODAY, max_pages=1).items) == 2
    assert client.requests_made == 2 and slept == [2.0]


def test_a_wrong_request_is_not_retried():
    fake = FakeNaver()
    fake.scripted = [HttpError("응답 코드 400", status=400)]
    client, slept = make_client(fake)
    with pytest.raises(HttpError):
        client.fetch_since(QUERY, TODAY, max_pages=1)
    assert client.requests_made == 1 and slept == []


def bad_page(**changes):
    page = {"total": 1, "start": 1, "display": 1, "items": [article(1, NOON)]}
    page.update(changes)
    return page


@pytest.mark.parametrize("response", [
    bad_page(items="기사"),                                      # 목록이 아님
    bad_page(items=["기사"]),                                    # 한 건이 묶음이 아님
    bad_page(total="많음"),
    bad_page(total=-1),
    bad_page(total=True),
    {"items": [article(1, NOON)]},                               # total 없음
    bad_page(items=[{**article(1, NOON), "title": None}]),
    bad_page(items=[{k: v for k, v in article(1, NOON).items() if k != "link"}]),
    bad_page(items=[{**article(1, NOON), "link": "  "}]),
    bad_page(items=[{**article(1, NOON), "pubDate": "어제"}]),   # 시각이 아님
    bad_page(items=[{**article(1, NOON), "pubDate": "Mon, 05 Jan 2026 12:00:00 -0000"}]),   # 시간대를 알 수 없음
])
def test_a_response_of_another_shape_is_an_error(response):
    fake = FakeNaver()
    fake.scripted = [response]
    client, _ = make_client(fake)
    with pytest.raises(NaverUnexpectedResponse):
        client.fetch_since(QUERY, TODAY, max_pages=1)


def test_errors_do_not_contain_the_credentials():
    fake = FakeNaver()
    fake.scripted = [HttpError("응답 코드", status=401)]
    client, _ = make_client(fake)
    with pytest.raises(NaverAuthError) as caught:
        client.fetch_since(QUERY, TODAY, max_pages=1)
    error = caught.value
    assert CLIENT_SECRET not in str(error) + repr(error) and CLIENT_ID not in str(error) + repr(error)
    assert error.__cause__ is None


# ── 요청 수 상한 ──────────────────────────────────────────────────────────────

def test_no_request_is_sent_beyond_the_limit():
    fake = FakeNaver({QUERY: articles_from(NOON, 60, minutes_apart=1)})
    client, _ = make_client(fake, page_size=10, request_limit=2)
    with pytest.raises(RequestBudgetSpent):
        client.fetch_since(QUERY, TODAY, max_pages=5)
    assert len(fake.calls) == 2 == client.requests_made       # 셋째 요청은 나가지 않았다
    assert client.request_limit == 2


def test_retries_count_against_the_limit():
    fake = FakeNaver({QUERY: articles_from(NOON, 2)})
    fake.scripted = [HttpError("서버 오류", status=503, retryable=True)] * 2
    client, _ = make_client(fake, attempts=3, request_limit=2)
    with pytest.raises(RequestBudgetSpent):
        client.fetch_since(QUERY, TODAY, max_pages=1)
    assert len(fake.calls) == 2      # 세 번째 시도는 상한에 막혔다


def test_a_limit_of_zero_sends_nothing():
    fake = FakeNaver({QUERY: articles_from(NOON, 2)})
    client, _ = make_client(fake, request_limit=0)
    with pytest.raises(RequestBudgetSpent):
        client.fetch_since(QUERY, TODAY, max_pages=1)
    assert fake.calls == []


def test_the_wait_between_requests_is_kept():
    waits = []

    class RecordingThrottle(Throttle):
        def wait(self):
            waits.append(len(fake.calls))

    fake = FakeNaver({QUERY: articles_from(NOON, 30, minutes_apart=1)})
    client = NaverNewsClient(CLIENT_ID, CLIENT_SECRET, throttle=RecordingThrottle(0),
                             budget=RequestBudget(10), page_size=10, fetch=fake)
    client.fetch_since(QUERY, TODAY - timedelta(days=1), max_pages=3)
    assert waits == [0, 1, 2]        # 요청마다, 보내기 직전에 한 번씩
