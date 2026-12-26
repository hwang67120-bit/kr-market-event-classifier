import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kmec.collect.http import (
    MAX_ERROR_BODY_BYTES,
    USER_AGENT,
    HttpError,
    RequestBudget,
    RequestBudgetSpent,
    Throttle,
    call_with_retries,
    get_bytes,
    get_json,
)

SECRET = "SECRET-VALUE-0123456789"


# ── 요청 간격 ─────────────────────────────────────────────────────────────────

class FakeTime:
    """기다린 만큼만 시간이 가는 가짜 시계."""

    def __init__(self):
        self.now = 100.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_first_call_does_not_wait():
    fake = FakeTime()
    Throttle(1.0, fake.clock, fake.sleep).wait()
    assert fake.slept == []


def test_calls_are_spaced_by_at_least_the_interval():
    fake = FakeTime()
    throttle = Throttle(1.0, fake.clock, fake.sleep)
    starts = []
    for work in (0.0, 0.3, 2.5, 0.99):  # 요청 하나가 걸리는 시간
        throttle.wait()
        starts.append(fake.now)
        fake.now += work
    gaps = [later - earlier for earlier, later in zip(starts, starts[1:])]
    assert all(gap >= 1.0 - 1e-9 for gap in gaps)
    assert fake.slept == pytest.approx([1.0, 0.7])  # 2.5초 걸린 뒤에는 기다리지 않는다


def test_negative_interval_is_rejected():
    with pytest.raises(ValueError):
        Throttle(-1)


# ── 요청 수 상한 ──────────────────────────────────────────────────────────────

def test_a_budget_lets_through_exactly_its_limit():
    budget = RequestBudget(2)
    budget.spend()
    budget.spend()
    with pytest.raises(RequestBudgetSpent) as caught:
        budget.spend()
    assert (budget.spent, budget.limit) == (2, 2)      # 막힌 것은 세지 않는다
    assert "상한(2)" in str(caught.value)


def test_a_budget_of_zero_lets_nothing_through():
    budget = RequestBudget(0)
    with pytest.raises(RequestBudgetSpent):
        budget.spend()
    assert budget.spent == 0


@pytest.mark.parametrize("limit", [-1, 1.5, "3", None, True])
def test_a_budget_needs_a_whole_number_that_is_not_negative(limit):
    with pytest.raises(ValueError):
        RequestBudget(limit)


def test_a_spent_budget_is_not_retried():
    budget = RequestBudget(0)
    slept = []
    with pytest.raises(RequestBudgetSpent):
        call_with_retries(budget.spend, attempts=3, sleep=slept.append)
    assert slept == []


# ── 다시 시도 ─────────────────────────────────────────────────────────────────

class Flaky:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def temporary():
    return HttpError("일시적 실패", retryable=True)


def test_retries_until_success_with_growing_delays():
    slept = []
    call = Flaky(temporary(), temporary(), "ok")
    assert call_with_retries(call, attempts=3, sleep=slept.append) == "ok"
    assert call.calls == 3
    assert slept == [2.0, 4.0]


def test_gives_up_after_the_last_attempt():
    slept = []
    call = Flaky(temporary(), temporary(), temporary())
    with pytest.raises(HttpError):
        call_with_retries(call, attempts=3, sleep=slept.append)
    assert call.calls == 3
    assert slept == [2.0, 4.0]  # 마지막 실패 뒤에는 기다리지 않는다


def test_a_permanent_failure_is_not_retried():
    slept = []
    call = Flaky(HttpError("인증 실패", status=401), "ok")
    with pytest.raises(HttpError):
        call_with_retries(call, attempts=3, sleep=slept.append)
    assert call.calls == 1 and slept == []


def test_an_ordinary_error_is_not_retried():
    call = Flaky(KeyError("x"), "ok")
    with pytest.raises(KeyError):
        call_with_retries(call, attempts=3, sleep=lambda s: None)
    assert call.calls == 1


def test_attempts_must_be_positive():
    with pytest.raises(ValueError):
        call_with_retries(lambda: 1, attempts=0)


# ── JSON 받기 (이 컴퓨터 안에 띄운 가짜 서버로 확인) ──────────────────────────

RAW_BODY = bytes(range(256)) * 4     # 글이 아닌 바이트 1,024개
REFUSAL_BODY = '{"까닭": "지어낸 거절", "returnReasonCode": "30"}'.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    seen = []
    seen_headers = []

    def do_GET(self):
        Handler.seen.append((self.path, self.headers.get("User-Agent")))
        Handler.seen_headers.append(dict(self.headers))
        if self.path.startswith("/ok"):
            self._send(200, json.dumps({"status": "000", "말": "한글"}).encode("utf-8"))
        elif self.path.startswith("/list"):
            self._send(200, b"[1, 2]")
        elif self.path.startswith("/raw"):
            self._send(200, RAW_BODY)
        elif self.path.startswith("/html"):
            self._send(200, b"<html>maintenance</html>")
        elif self.path.startswith("/busy"):
            self._send(503, b"busy")
        elif self.path.startswith("/refused"):
            self._send(403, REFUSAL_BODY)
        elif self.path.startswith("/longerror"):
            self._send(400, b"x" * (MAX_ERROR_BODY_BYTES + 500))
        elif self.path.startswith("/toomany"):
            self._send(429, b"slow down")
        else:
            self._send(404, b"no")

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # 시험 출력에 접속 기록을 찍지 않는다
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_get_json_sends_params_and_reads_utf8(server):
    Handler.seen.clear()
    data = get_json(f"{server}/ok", {"a": "1", "이름": "값"}, timeout=5)
    assert data == {"status": "000", "말": "한글"}
    path, agent = Handler.seen[-1]
    assert path.startswith("/ok?a=1&")
    assert agent == USER_AGENT


def test_get_json_sends_extra_headers_and_keeps_its_own(server):
    get_json(f"{server}/ok", {"a": "1"}, timeout=5, headers={"X-Test-Key": SECRET})
    sent = Handler.seen_headers[-1]
    assert sent["X-Test-Key"] == SECRET
    assert sent["User-Agent"] == USER_AGENT and sent["Accept"] == "application/json"
    assert SECRET not in Handler.seen[-1][0]           # 주소에는 넣지 않는다


@pytest.mark.parametrize("path", ["/busy", "/missing", "/html", "/list"])
def test_errors_never_contain_the_headers(server, path):
    with pytest.raises(HttpError) as caught:
        get_json(f"{server}{path}", {"a": "1"}, timeout=5, headers={"X-Test-Key": SECRET})
    error = caught.value
    assert SECRET not in str(error) and SECRET not in repr(error)
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize("path, status, retryable", [
    ("/busy", 503, True),       # 서버 쪽 문제: 다시 해 볼 만함
    ("/toomany", 429, True),    # 너무 잦은 요청: 기다렸다 다시
    ("/missing", 404, False),   # 주소가 틀림: 다시 해도 같음
])
def test_http_errors_carry_status_and_retry_hint(server, path, status, retryable):
    with pytest.raises(HttpError) as caught:
        get_json(f"{server}{path}", {"crtfc_key": SECRET}, timeout=5)
    assert caught.value.status == status
    assert caught.value.retryable is retryable


def test_non_json_body_is_a_retryable_error(server):
    with pytest.raises(HttpError) as caught:
        get_json(f"{server}/html", {"crtfc_key": SECRET}, timeout=5)
    assert caught.value.retryable is True


def test_json_that_is_not_an_object_is_an_error(server):
    with pytest.raises(HttpError):
        get_json(f"{server}/list", {"crtfc_key": SECRET}, timeout=5)


def test_connection_failure_is_retryable():
    with pytest.raises(HttpError) as caught:
        get_json("http://127.0.0.1:1/x", {"crtfc_key": SECRET}, timeout=2)
    assert caught.value.retryable is True


@pytest.mark.parametrize("path", ["/busy", "/missing", "/html", "/list"])
def test_errors_never_contain_the_query_string(server, path):
    """오류 글, 그리고 오류에 딸려 가는 원래 오류 어디에도 인증키가 없어야 한다."""
    with pytest.raises(HttpError) as caught:
        get_json(f"{server}{path}", {"crtfc_key": SECRET}, timeout=5)
    error = caught.value
    assert SECRET not in str(error) and SECRET not in repr(error)
    assert error.__cause__ is None and error.__context__ is None


def test_connection_error_does_not_contain_the_query_string():
    with pytest.raises(HttpError) as caught:
        get_json("http://127.0.0.1:1/x", {"crtfc_key": SECRET}, timeout=2)
    assert SECRET not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


# ── 파일 받기 ─────────────────────────────────────────────────────────────────

def test_get_bytes_returns_the_body_unchanged(server):
    Handler.seen.clear()
    assert get_bytes(f"{server}/raw", {"a": "1"}, timeout=5) == RAW_BODY
    path, agent = Handler.seen[-1]
    assert (path, agent) == ("/raw?a=1", USER_AGENT)


def test_get_bytes_asks_for_no_particular_kind_unless_told(server):
    get_bytes(f"{server}/raw", {}, timeout=5)
    assert Handler.seen_headers[-1].get("Accept") != "application/json"
    get_json(f"{server}/ok", {}, timeout=5)
    assert Handler.seen_headers[-1]["Accept"] == "application/json"


@pytest.mark.parametrize("max_bytes", [len(RAW_BODY), len(RAW_BODY) + 1, 10 ** 9])
def test_a_body_within_the_size_limit_is_received(server, max_bytes):
    assert get_bytes(f"{server}/raw", {}, timeout=5, max_bytes=max_bytes) == RAW_BODY


@pytest.mark.parametrize("max_bytes", [0, 1, len(RAW_BODY) - 1])
def test_a_body_over_the_size_limit_is_refused_and_not_retried(server, max_bytes):
    with pytest.raises(HttpError, match="너무 큽니다") as raised:
        get_bytes(f"{server}/raw", {"key": "SECRETVALUE"}, timeout=5, max_bytes=max_bytes)
    assert raised.value.retryable is False and "SECRETVALUE" not in str(raised.value)


def test_get_bytes_reports_http_errors_like_get_json(server):
    with pytest.raises(HttpError) as raised:
        get_bytes(f"{server}/busy", {"key": "SECRETVALUE"}, timeout=5)
    assert (raised.value.status, raised.value.retryable) == (503, True)
    assert "SECRETVALUE" not in str(raised.value) and raised.value.__cause__ is None


# ── 오류 응답에 딸려 온 글 ────────────────────────────────────────────────────

@pytest.mark.parametrize("get", [get_json, get_bytes])
def test_an_http_error_carries_the_body_that_came_with_it_but_not_in_its_words(server, get):
    with pytest.raises(HttpError) as caught:
        get(f"{server}/refused", {"key": "SECRETVALUE"}, timeout=5)
    assert caught.value.status == 403 and caught.value.body == REFUSAL_BODY
    assert "returnReasonCode" not in str(caught.value) and "지어낸" not in str(caught.value)


def test_only_the_start_of_a_long_error_body_is_kept(server):
    with pytest.raises(HttpError) as caught:
        get_bytes(f"{server}/longerror", {}, timeout=5)
    assert caught.value.body == b"x" * MAX_ERROR_BODY_BYTES and MAX_ERROR_BODY_BYTES == 4000


def test_an_error_that_is_not_an_http_error_has_an_empty_body():
    assert HttpError("연결 실패").body == b""
    with pytest.raises(HttpError) as caught:
        get_bytes("http://127.0.0.1:9/none", {}, timeout=2)
    assert caught.value.body == b""
