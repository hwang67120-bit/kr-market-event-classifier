"""DART 공시 목록 받기.

근거: opendart.fss.or.kr 개발가이드 > 공시정보 > 공시검색 (2026-12-16 직접 읽음).
- 주소: https://opendart.fss.or.kr/api/list.json
- 한 쪽에 최대 100건. 고유번호 없이 찾으면 기간은 3개월까지 → 여기서는 하루씩 받는다.
- 접수 시각은 주지 않고 접수일자(YYYYMMDD)만 준다.
- 정정 보고서는 새 접수번호로 따로 온다 (last_reprt_at 기본값 N).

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

from kmec.collect.http import Throttle, call_with_retries, get_json

LIST_URL = "https://opendart.fss.or.kr/api/list.json"

_RCEPT_NO = re.compile(r"[0-9]{14}")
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


class FilingListSource(Protocol):
    """하루 치 공시 목록을 내주는 것. DART 수집기와 견본 수집기가 이 모양이다."""
    requests_made: int

    def fetch_day(self, day: date, corp_cls: str) -> DayResult: ...


class DartClient:
    def __init__(self, api_key: str, *, throttle: Throttle, page_count: int = 100,
                 timeout: float = 30, attempts: int = 3,
                 fetch: Callable[[str, dict[str, str], float], dict] = get_json,
                 sleep: Callable[[float], None] = time.sleep):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("인증키가 비어 있습니다")
        self._api_key = api_key.strip()
        self._throttle = throttle
        self._page_count = page_count
        self._timeout = timeout
        self._attempts = attempts
        self._fetch = fetch
        self._sleep = sleep
        self.requests_made = 0  # 다시 시도한 것도 센다. 한도는 요청 수로 따지기 때문이다.

    def __repr__(self) -> str:  # 인증키가 기록이나 오류 글에 찍히지 않게 한다
        return f"DartClient(requests_made={self.requests_made})"

    def _request_page(self, day: date, corp_cls: str, page_no: int) -> dict:
        params = {
            "crtfc_key": self._api_key,
            "bgn_de": day.strftime("%Y%m%d"),
            "end_de": day.strftime("%Y%m%d"),
            "corp_cls": corp_cls,
            "sort": "date",
            "sort_mth": "asc",
            "page_no": str(page_no),
            "page_count": str(self._page_count),
        }

        def once() -> dict:
            self._throttle.wait()
            self.requests_made += 1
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
            try:
                total = int(response["total_count"])
                total_page = int(response["total_page"])
                page_items = response["list"]
            except (KeyError, TypeError, ValueError) as error:
                raise DartUnexpectedResponse(f"쪽 정보를 읽을 수 없습니다: {error!r}") from None
            if not isinstance(page_items, list) or total_page > _MAX_PAGES:
                raise DartUnexpectedResponse(f"응답 모양이 다릅니다 (total_page={total_page})")
            for item in page_items:
                if not isinstance(item, dict):
                    raise DartUnexpectedResponse("목록의 한 건이 이름과 값의 묶음이 아닙니다")
                rcept_no = item.get("rcept_no")
                if not isinstance(rcept_no, str) or not _RCEPT_NO.fullmatch(rcept_no):
                    raise DartUnexpectedResponse(f"접수번호가 14자리 숫자가 아닙니다: {rcept_no!r}")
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
