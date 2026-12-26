"""바깥 API를 부를 때 함께 쓰는 것: 요청 간격, 요청 수 상한, 다시 시도, JSON 받기, 파일 받기.

오류 글에는 주소의 물음표 뒤쪽과 요청 머리(헤더)를 넣지 않는다. 인증키가 거기에 들어 있기 때문이다.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import TypeVar

USER_AGENT = "kmec-collector"
MAX_ERROR_BODY_BYTES = 4000

T = TypeVar("T")


class HttpError(RuntimeError):
    """요청이 실패했다. retryable이면 잠시 뒤 다시 해 볼 만한 실패다.

    body는 오류 응답에 딸려 온 글의 앞부분이다 (없으면 빈 것). 오류 코드를 읽는 데만 쓰고, 오류 글에는 넣지 않는다.
    """

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False, body: bytes = b""):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.body = body


def get_bytes(url: str, params: dict[str, str], timeout: float,
              headers: dict[str, str] | None = None, max_bytes: int | None = None) -> bytes:
    """GET으로 불러 받은 것을 그대로(바이트로) 돌려준다. max_bytes를 주면 그보다 큰 응답은 받지 않고 오류를 낸다."""
    request = urllib.request.Request(
        url + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": USER_AGENT, **(headers or {})},
    )
    # 원래 오류에는 인증키가 든 전체 주소가 들어 있다. 그 오류가 새 오류에 딸려 가지 않도록
    # except 안에서 올리지 않고, 필요한 것만 꺼내 밖에서 새로 올린다.
    failure: HttpError | None = None
    body = b""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read() if max_bytes is None else response.read(max_bytes + 1)
    except urllib.error.HTTPError as error:
        failure = HttpError(f"{url} 응답 코드 {error.code}", status=error.code,
                            retryable=error.code >= 500 or error.code == 429, body=_error_body(error))
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        failure = HttpError(f"{url} 연결 실패 ({type(error).__name__})", retryable=True)
    if failure is not None:
        raise failure
    if max_bytes is not None and len(body) > max_bytes:
        raise HttpError(f"{url} 응답이 너무 큽니다 ({max_bytes}바이트를 넘음)")
    return body


def _error_body(error: urllib.error.HTTPError) -> bytes:
    """오류 응답에 딸려 온 글의 앞부분. 읽지 못하면 빈 것."""
    try:
        return error.read(MAX_ERROR_BODY_BYTES)
    except (OSError, ValueError):
        return b""


def get_json(url: str, params: dict[str, str], timeout: float,
             headers: dict[str, str] | None = None) -> dict:
    """GET으로 불러 JSON 묶음을 돌려준다. headers는 함께 보낼 요청 머리(인증 정보 등)다."""
    body = get_bytes(url, params, timeout, {"Accept": "application/json", **(headers or {})})
    failure: HttpError | None = None
    data = None
    try:
        data = json.loads(body.decode("utf-8"))
    except ValueError:
        failure = HttpError(f"{url} 응답이 JSON이 아닙니다 (길이 {len(body)})", retryable=True)
    if failure is not None:
        raise failure
    if not isinstance(data, dict):
        raise HttpError(f"{url} 응답이 이름과 값의 묶음이 아닙니다")
    return data


class Throttle:
    """요청과 요청 사이에 정한 시간 이상을 둔다."""

    def __init__(self, min_interval: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if min_interval < 0:
            raise ValueError("간격은 0 이상이어야 합니다")
        self._min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        """요청 직전에 부른다. 직전 요청에서 시간이 덜 지났으면 그만큼 기다린다."""
        if self._last is not None:
            remaining = self._last + self._min_interval - self._clock()
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


class RequestBudgetSpent(RuntimeError):
    """보낼 수 있는 요청 수를 다 썼다. 다시 시도하지 않는다."""


class RequestBudget:
    """보낼 수 있는 요청 수의 상한. 요청을 보내기 직전에 spend()를 부른다.

    상한에 닿은 뒤에는 spend()가 오류를 내므로, 그 요청은 나가지 않는다.
    """

    def __init__(self, limit: int):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"상한은 0 이상의 정수여야 합니다: {limit!r}")
        self.limit = limit
        self.spent = 0

    def spend(self) -> None:
        if self.spent >= self.limit:
            raise RequestBudgetSpent(f"요청 {self.spent}번으로 요청 수 상한({self.limit})에 닿았습니다")
        self.spent += 1


def call_with_retries(call: Callable[[], T], *, attempts: int, base_delay: float = 2.0,
                      sleep: Callable[[float], None] = time.sleep) -> T:
    """다시 해 볼 만한 실패(retryable)면 2초, 4초, 8초… 기다렸다가 다시 한다.

    그 밖의 실패는 바로 올린다. attempts는 처음 한 번을 포함한 횟수다.
    """
    if attempts < 1:
        raise ValueError("attempts는 1 이상이어야 합니다")
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as error:
            if attempt == attempts or not getattr(error, "retryable", False):
                raise
            sleep(base_delay * 2 ** (attempt - 1))
    raise AssertionError("여기에 올 수 없습니다")
