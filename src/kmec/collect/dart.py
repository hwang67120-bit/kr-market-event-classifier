"""DART 공시 목록 받기와 회사 고유번호 파일 받기.

근거: opendart.fss.or.kr 개발가이드 > 공시정보 > 공시검색 (2026-12-16 직접 읽음, 2026-12-26 다시 읽음).
- 주소: https://opendart.fss.or.kr/api/list.json
- 한 쪽에 최대 100건. 고유번호 없이 찾으면 기간은 3개월까지 → 모으는 쪽(fetch_day)은 하루씩 받는다.
- 접수 시각은 주지 않고 접수일자(YYYYMMDD)만 준다.
- 정정 보고서는 새 접수번호로 따로 온다 (last_reprt_at 기본값 N).
- 시작일을 적지 않으면 종료일과 같은 날로 본다. 종료일을 적지 않으면 오늘이다. 그래서 늘 둘 다 적어 보낸다.
- 법인 구분(corp_cls)을 적지 않으면 모든 시장을 준다. 정렬의 기본값은 접수일자 내림차순(새 것부터)이다.

근거: 같은 개발가이드 > 공시정보 > 고유번호 (2026-12-26 직접 읽음).
- 주소: https://opendart.fss.or.kr/api/corpCode.xml  받는 것은 압축 파일(zip) 하나다.
- 그 안의 XML에 회사마다 고유번호(8자리), 정식 명칭, 종목 코드(상장 회사만 6자리), 최종 변경 일자가 있다.
- 하루 요청 한도는 보통 20,000건이다 (메시지 020).

확인하지 못한 가정 (첫 실제 호출 때 본다):
- 접수일자 오름차순으로 받으면, 하루 안에서 쪽을 넘기는 동안 순서가 바뀌지 않는다.
  바뀌어서 빠진 것이 생기면 fetch_day가 건수 검사에서 오류를 낸다.
"""
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from kmec.collect.http import RequestBudget, Throttle, call_with_retries, get_bytes, get_json

LIST_URL = "https://opendart.fss.or.kr/api/list.json"
CORP_CODE_URL = "https://opendart.fss.or.kr/api/corpCode.xml"
MAX_CORP_CODE_FILE_BYTES = 50 * 1024 * 1024   # 이보다 큰 파일은 받지 않는다

_RCEPT_NO = re.compile(r"[0-9]{14}")
_CORP_CODE = re.compile(r"[0-9]{8}")
_STATUS_IN_XML = re.compile(rb"<status>\s*([0-9]{3})\s*</status>")
_ZIP_START = b"PK"
_MAX_PAGES = 1000  # 하루에 10만 건이 넘는 일은 없다고 본다. 넘으면 응답이 이상한 것이다.


class DartError(RuntimeError):
    """DART가 오류를 돌려줬다. status는 DART의 메시지 코드다."""

    def __init__(self, message: str, *, status: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class DartAuthError(DartError):
    """인증키 문제 (010 미등록, 011 사용 중지, 012 접근 불가 IP, 901 기간 만료)."""


class DartLimitExceeded(DartError):
    """요청 한도 초과 (020). 다시 시도하지 않는다."""


class DartMaintenance(DartError):
    """시스템 점검 중 (800)."""


class DartUnexpectedResponse(DartError):
    """응답이 문서에 적힌 모양과 다르다."""


class DartIncomplete(DartError):
    """받은 건수가 DART가 알려 준 총 건수와 다르다."""


_STATUS_ERRORS = {
    "010": DartAuthError, "011": DartAuthError, "012": DartAuthError, "901": DartAuthError,
    "020": DartLimitExceeded,
    "800": DartMaintenance,
}


@dataclass(frozen=True, slots=True)
class DayResult:
    items: tuple[dict, ...]
    reported_total: int  # DART가 알려 준 총 건수


@dataclass(frozen=True, slots=True)
class RecentFilings:
    """기간의 공시를 새 것부터 받은 것. 쪽 수 상한 때문에 다 받지 못했을 수 있다."""
    items: tuple[dict, ...]   # 새 것부터
    reported_total: int       # DART가 알려 준, 그 기간의 총 건수
    pages_fetched: int
    total_pages: int

    @property
    def complete(self) -> bool:
        """그 기간의 공시를 모두 받았는가."""
        return self.pages_fetched >= self.total_pages


class FilingListSource(Protocol):
    """하루 치 공시 목록을 내주는 것. DART 수집기와 견본 수집기가 이 모양이다."""
    requests_made: int

    def fetch_day(self, day: date, corp_cls: str) -> DayResult: ...


class DartClient:
    def __init__(self, api_key: str, *, throttle: Throttle, page_count: int = 100,
                 timeout: float = 30, attempts: int = 3, budget: RequestBudget | None = None,
                 fetch: Callable[[str, dict[str, str], float], dict] = get_json,
                 fetch_file: Callable[..., bytes] = get_bytes,
                 sleep: Callable[[float], None] = time.sleep):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("인증키가 비어 있습니다")
        self._api_key = api_key.strip()
        self._throttle = throttle
        self._page_count = page_count
        self._timeout = timeout
        self._attempts = attempts
        self._budget = budget          # 요청 수 상한. 없으면 세기만 한다
        self._fetch = fetch
        self._fetch_file = fetch_file
        self._sleep = sleep
        self.requests_made = 0  # 다시 시도한 것도 센다. 한도는 요청 수로 따지기 때문이다.

    def __repr__(self) -> str:  # 인증키가 기록이나 오류 글에 찍히지 않게 한다
        return f"DartClient(requests_made={self.requests_made})"

    def _before_request(self) -> None:
        """요청 하나를 보내기 직전에 부른다: 간격을 두고, 요청 수 상한을 보고, 센다."""
        self._throttle.wait()
        if self._budget is not None:
            self._budget.spend()
        self.requests_made += 1

    def _request_list(self, conditions: dict[str, str], page_no: int) -> dict:
        """공시 목록의 한 쪽을 받는다. conditions는 기간, 시장, 회사, 정렬 같은 조건이다."""
        params = {"crtfc_key": self._api_key, **conditions,
                  "page_no": str(page_no), "page_count": str(self._page_count)}

        def once() -> dict:
            self._before_request()
            response = self._fetch(LIST_URL, params, self._timeout)
            status = response.get("status")
            message = response.get("message", "")
            if status in ("000", "013"):  # 013 = 조회된 자료 없음
                return response
            if status in _STATUS_ERRORS:
                raise _STATUS_ERRORS[status](f"DART {status}: {message}", status=status)
            if status == "900":  # 정의되지 않은 오류. 일시적일 수 있어 다시 해 본다.
                raise DartError(f"DART 900: {message}", status=status, retryable=True)
            raise DartError(f"DART {status}: {message}", status=str(status))

        return call_with_retries(once, attempts=self._attempts, sleep=self._sleep)

    def _request_page(self, day: date, corp_cls: str, page_no: int) -> dict:
        return self._request_list({"bgn_de": day.strftime("%Y%m%d"), "end_de": day.strftime("%Y%m%d"),
                                   "corp_cls": corp_cls, "sort": "date", "sort_mth": "asc"}, page_no)

    @staticmethod
    def _page_parts(response: dict) -> tuple[int, int, list]:
        """응답 한 쪽에서 총 건수, 총 쪽 수, 그 쪽의 공시들을 꺼낸다."""
        try:
            total, total_page, page_items = int(response["total_count"]), int(response["total_page"]), response["list"]
        except (KeyError, TypeError, ValueError) as error:
            raise DartUnexpectedResponse(f"쪽 정보를 읽을 수 없습니다: {error!r}") from None
        if not isinstance(page_items, list) or total_page > _MAX_PAGES:
            raise DartUnexpectedResponse(f"응답 모양이 다릅니다 (total_page={total_page})")
        return total, total_page, page_items

    @staticmethod
    def _checked_rcept_no(item: object) -> str:
        if not isinstance(item, dict):
            raise DartUnexpectedResponse("목록의 한 건이 이름과 값의 묶음이 아닙니다")
        rcept_no = item.get("rcept_no")
        if not isinstance(rcept_no, str) or not _RCEPT_NO.fullmatch(rcept_no):
            raise DartUnexpectedResponse(f"접수번호가 14자리 숫자가 아닙니다: {rcept_no!r}")
        return rcept_no

    def fetch_day(self, day: date, corp_cls: str) -> DayResult:
        """하루 치 공시 목록을 한 시장에 대해 모두 받는다."""
        if not isinstance(day, date) or isinstance(day, datetime):
            raise ValueError(f"날짜여야 합니다: {day!r}")
        expected_day = day.strftime("%Y%m%d")
        items: dict[str, dict] = {}
        total = 0
        page_no, total_page = 1, 1
        while page_no <= total_page:
            response = self._request_page(day, corp_cls, page_no)
            if response["status"] == "013":
                if page_no == 1:
                    return DayResult(items=(), reported_total=0)
                raise DartIncomplete(f"{day} {corp_cls}: {page_no}쪽에서 자료가 끊겼습니다")
            total, total_page, page_items = self._page_parts(response)
            for item in page_items:
                rcept_no = self._checked_rcept_no(item)
                if item.get("rcept_dt") != expected_day:
                    raise DartUnexpectedResponse(
                        f"{expected_day}를 물었는데 다른 날의 공시가 왔습니다: "
                        f"{rcept_no} ({item.get('rcept_dt')!r})"
                    )
                items[rcept_no] = item
            page_no += 1
        if len(items) != total:
            raise DartIncomplete(
                f"{day} {corp_cls}: DART는 {total}건이라는데 {len(items)}건을 받았습니다"
            )
        return DayResult(items=tuple(items.values()), reported_total=total)

    def fetch_recent(self, first: date, last: date, *, corp_code: str = "", max_pages: int = 1) -> RecentFilings:
        """기간(양 끝 포함)의 공시를 새 것부터 max_pages쪽까지 받는다. 시장은 가리지 않는다.

        corp_code를 주면 그 회사의 공시만 받는다. 주지 않으면 기간이 3개월을 넘을 수 없다 (DART의 규칙).
        다 받지 못했으면 돌려준 것의 complete가 False다. 건수가 맞는지는 따지지 않는다. 물을 때마다 새로
        받아 보여 주는 데 쓰는 것이고, 받는 사이에 새 공시가 올라오면 쪽이 밀려 같은 공시가 두 번 올 수 있다.
        """
        for day in (first, last):
            if not isinstance(day, date) or isinstance(day, datetime):
                raise ValueError(f"날짜여야 합니다: {day!r}")
        if first > last:
            raise ValueError(f"첫날({first})이 끝날({last})보다 뒤입니다")
        if corp_code and not _CORP_CODE.fullmatch(corp_code):
            raise ValueError(f"고유번호는 숫자 8자리여야 합니다: {corp_code!r}")
        if max_pages < 1:
            raise ValueError(f"받을 쪽 수는 1 이상이어야 합니다: {max_pages!r}")
        first_text, last_text = first.strftime("%Y%m%d"), last.strftime("%Y%m%d")
        conditions = {"bgn_de": first_text, "end_de": last_text, "sort": "date", "sort_mth": "desc"}
        if corp_code:
            conditions["corp_code"] = corp_code
        items: dict[str, dict] = {}
        total = pages_fetched = 0
        total_pages = 1
        while pages_fetched < min(total_pages, max_pages):
            response = self._request_list(conditions, pages_fetched + 1)
            pages_fetched += 1
            if response["status"] == "013":   # 그 기간에 공시가 없다. 받는 사이에 줄어든 경우도 여기서 멈춘다
                total_pages = pages_fetched
                break
            total, total_pages, page_items = self._page_parts(response)
            for item in page_items:
                rcept_no = self._checked_rcept_no(item)
                received_day = item.get("rcept_dt")
                if not isinstance(received_day, str) or not first_text <= received_day <= last_text:
                    raise DartUnexpectedResponse(
                        f"{first_text}~{last_text}를 물었는데 다른 날의 공시가 왔습니다: {rcept_no} ({received_day!r})")
                items.setdefault(rcept_no, item)
        return RecentFilings(tuple(items.values()), total, pages_fetched, total_pages)

    def fetch_corp_code_file(self) -> bytes:
        """회사 고유번호 파일(압축 파일)을 받는다. 요청 한 번이다. 받은 그대로 돌려준다."""
        def once() -> bytes:
            self._before_request()
            body = self._fetch_file(CORP_CODE_URL, {"crtfc_key": self._api_key}, self._timeout,
                                    max_bytes=MAX_CORP_CODE_FILE_BYTES)
            if body.startswith(_ZIP_START):
                return body
            # 압축 파일이 아니면 오류를 알리는 XML이다 (인증키 문제, 한도 초과 등)
            found = _STATUS_IN_XML.search(body[:2000])
            status = found.group(1).decode("ascii") if found else None
            if status in _STATUS_ERRORS:
                raise _STATUS_ERRORS[status](f"DART {status}: 회사 고유번호 파일을 받지 못했습니다", status=status)
            raise DartUnexpectedResponse(f"회사 고유번호 파일이 압축 파일이 아닙니다 (DART 메시지 코드 {status}, 길이 {len(body)})")

        return call_with_retries(once, attempts=self._attempts, sleep=self._sleep)
