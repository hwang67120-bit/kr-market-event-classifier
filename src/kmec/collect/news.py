"""네이버 뉴스 검색으로 기사 제목 받기.

근거: api.ncloud-docs.com > NAVER API HUB > 검색 > 뉴스 검색 결과 조회 (2026-12-17 직접 읽고, 실제 호출로 확인).
- 주소: https://naverapihub.apigw.ntruss.com/search/v1/news
- 인증 정보는 주소가 아니라 요청 머리(헤더)에 넣는다.
- 한 번에 100건까지 받는다(display). 시작 위치(start)는 1000까지라, 한 검색어로는 최신 1,000건쯤까지만 받을 수 있다.
- sort=date 는 새 기사가 먼저 온다.
- 제목에는 검색어와 겹친 곳에 <b> 꼬리표가 붙고, 따옴표 같은 글자는 &quot; 꼴로 온다.
  여기서는 받은 그대로 둔다. 떼는 일은 정제에서 한다.
- 기사 요약(description)은 받지만 돌려주지 않는다. 이 프로젝트는 제목만 쓴다.

무료 한도 안에서만 쓴다. 요청을 보내기 직전마다 요청 수 상한(RequestBudget)을 확인한다.
"""
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol

from kmec.collect.http import HttpError, RequestBudget, Throttle, call_with_retries, get_json
from kmec.store.clock import kst_day

NEWS_URL = "https://naverapihub.apigw.ntruss.com/search/v1/news"
ID_HEADER = "X-NCP-APIGW-API-KEY-ID"
SECRET_HEADER = "X-NCP-APIGW-API-KEY"
LAST_START = 1000   # 네이버가 받아 주는 가장 큰 시작 위치


class NaverError(RuntimeError):
    """네이버가 오류를 돌려줬다. status는 HTTP 응답 코드다."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class NaverAuthError(NaverError):
    """인증 정보가 틀렸거나(401) 이 API를 쓸 수 없다(403)."""


class NaverLimitExceeded(NaverError):
    """네이버 쪽 호출 한도를 넘었다(429). 다시 시도하지 않는다."""


class NaverUnexpectedResponse(NaverError):
    """응답이 문서에 적힌 모양과 다르다."""


_STATUS_ERRORS = {401: NaverAuthError, 403: NaverAuthError, 429: NaverLimitExceeded}


@dataclass(frozen=True, slots=True)
class NewsItem:
    title: str
    link: str             # 네이버 뉴스 주소. 네이버에 없는 기사는 원문 주소
    original_link: str    # 기사 원문 주소
    published_at: datetime

    @property
    def published_day(self) -> date:
        """기사가 나온 날 (한국 날짜)."""
        return kst_day(self.published_at)


@dataclass(frozen=True, slots=True)
class NewsResult:
    items: tuple[NewsItem, ...]   # 새 기사부터. 물은 날짜 이후에 나온 것만
    reached_oldest_day: bool      # 물은 날짜까지 빠짐없이 받았는가. False면 쪽 수 상한이나 1,000건 제한에 먼저 닿았다


class NewsSource(Protocol):
    """검색어의 최근 기사를 내주는 것."""
    requests_made: int
    request_limit: int

    def fetch_since(self, query: str, oldest_day: date, max_pages: int) -> NewsResult: ...


def _news_item(entry: object) -> NewsItem:
    if not isinstance(entry, dict):
        raise NaverUnexpectedResponse("기사 한 건이 이름과 값의 묶음이 아닙니다")
    values = {}
    for name in ("title", "link", "originallink", "pubDate"):
        value = entry.get(name)
        if not isinstance(value, str):
            raise NaverUnexpectedResponse(f"기사에 {name}이 없습니다")
        values[name] = value
    if not values["link"].strip():
        raise NaverUnexpectedResponse("기사의 주소(link)가 비어 있습니다")
    try:
        published_at = parsedate_to_datetime(values["pubDate"])
    except (TypeError, ValueError):
        raise NaverUnexpectedResponse(f"기사의 시각을 읽을 수 없습니다: {values['pubDate'][:40]!r}") from None
    if published_at.tzinfo is None:
        raise NaverUnexpectedResponse(f"기사의 시각에 시간대가 없습니다: {values['pubDate'][:40]!r}")
    return NewsItem(title=values["title"], link=values["link"].strip(),
                    original_link=values["originallink"].strip(), published_at=published_at)


def _read_page(response: dict) -> tuple[list[NewsItem], int]:
    """응답 한 쪽에서 기사들과, 검색에 걸린 전체 건수를 꺼낸다."""
    total, entries = response.get("total"), response.get("items")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0 or not isinstance(entries, list):
        raise NaverUnexpectedResponse(f"응답 모양이 다릅니다 (total={total!r})")
    return [_news_item(entry) for entry in entries], total


class NaverNewsClient:
    def __init__(self, client_id: str, client_secret: str, *, throttle: Throttle,
                 budget: RequestBudget, page_size: int = 100, timeout: float = 30, attempts: int = 3,
                 fetch: Callable[[str, dict[str, str], float, dict[str, str]], dict] = get_json,
                 sleep: Callable[[float], None] = time.sleep):
        for value in (client_id, client_secret):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("네이버 인증 정보가 비어 있습니다")
        self._auth_headers = {ID_HEADER: client_id.strip(), SECRET_HEADER: client_secret.strip()}
        self._throttle = throttle
        self._budget = budget
        self._page_size = page_size
        self._timeout = timeout
        self._attempts = attempts
        self._fetch = fetch
        self._sleep = sleep

    def __repr__(self) -> str:  # 인증 정보가 기록이나 오류 글에 찍히지 않게 한다
        return f"NaverNewsClient(requests_made={self.requests_made})"

    @property
    def requests_made(self) -> int:
        """보낸 요청 수. 다시 시도한 것도 센다. 한도는 요청 수로 따지기 때문이다."""
        return self._budget.spent

    @property
    def request_limit(self) -> int:
        return self._budget.limit

    def _request_page(self, query: str, start: int) -> dict:
        params = {"query": query, "display": str(self._page_size), "start": str(start), "sort": "date"}

        def once() -> dict:
            self._budget.spend()   # 상한에 닿았으면 여기서 멈춘다. 요청은 나가지 않는다
            self._throttle.wait()
            try:
                return self._fetch(NEWS_URL, params, self._timeout, self._auth_headers)
            except HttpError as error:
                known_error = _STATUS_ERRORS.get(error.status)
                if known_error is None:
                    raise
                raise known_error(f"네이버 응답 코드 {error.status}", status=error.status) from None

        return call_with_retries(once, attempts=self._attempts, sleep=self._sleep)

    def fetch_since(self, query: str, oldest_day: date, max_pages: int) -> NewsResult:
        """검색어의 기사를 새것부터 받아, oldest_day(한국 날짜) 이후에 나온 것을 돌려준다."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("검색어가 비어 있습니다")
        kept: list[NewsItem] = []
        start = 1
        for _ in range(max_pages):
            items, total = _read_page(self._request_page(query, start))
            kept += [item for item in items if item.published_day >= oldest_day]
            start += len(items)
            passed_oldest_day = any(item.published_day < oldest_day for item in items)
            no_more_results = len(items) < self._page_size or start > total
            if passed_oldest_day or no_more_results:
                return NewsResult(tuple(kept), reached_oldest_day=True)
            if start > LAST_START:
                break
        return NewsResult(tuple(kept), reached_oldest_day=False)
