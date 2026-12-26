"""지수의 하루 값 받기: 공공데이터포털 금융위원회_지수시세정보.

근거: data.go.kr/data/15094807 의 설명과 요청·응답 항목 (2026-12-27 직접 읽음).
- 주소: https://apis.data.go.kr/1160100/GetMarketIndexInfoService_V3/getStockMarketIndex_V3
- 실시간이 아니다. 하루 한 번 갱신되고, 그날 값은 다음 영업일 오후 1시 뒤에 나온다.
- 2020-01-01부터의 값만 있다.
- beginBasDt는 "크거나 같은" 날, endBasDt는 "작은" 날이다. 끝날은 들어가지 않으므로 하루를 더해 보낸다.
- 답의 항목: basDt(기준일자), idxNm(지수 이름), clpr(종가), mkp(시가), hipr(고가), lopr(저가),
  trqu(거래량), trPrc(거래대금).
- 인증키를 받아 주지 않으면 응답 코드 400·403과 함께 returnReasonCode가 든 묶음이 온다
  (2026-12-27에 12 "서비스가 없거나 폐기됨"과 30 "등록되지 않은 서비스키"를 직접 봤다).
  그 밖의 코드(20, 22, 31, 32)는 공공데이터포털의 공통 오류 코드표에 있는 것이고 직접 보지는 못했다.

확인하지 못한 가정. 이 자료의 활용신청이 되어 있지 않아 진짜 답을 받아 보지 못했다.
같은 곳의 주식시세 자료(GetStockSecuritiesInfoService_V3)가 준 답의 모양에 맞췄다.
- 숫자가 글자로 온다 ("178900"처럼). 수로 와도 읽는다.
- 줄은 response.body.items.item 목록에 있다. 한 건도 없을 때의 모양은 모른다.
  빈 목록, 빈 글, 항목이 없는 것을 모두 0건으로 읽는다.
- 코스피와 코스닥의 지수 이름이 "코스피", "코스닥"이다 (configs/base.toml 의 [market_index] names).
"""
import json
import re
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation

from kmec.collect.http import HttpError, RequestBudget, Throttle, call_with_retries, get_bytes
from kmec.domain.market_index import IndexDay, InvalidIndexDays

INDEX_URL = "https://apis.data.go.kr/1160100/GetMarketIndexInfoService_V3/getStockMarketIndex_V3"
SOURCE_NAME = "공공데이터포털 금융위원회_지수시세정보"
OK = "00"
_MAX_PAGES = 20     # 이보다 많은 쪽을 받게 되면 답이 이상한 것이다
_REASON_CODE = re.compile(r'returnReasonCode"?\s*[:>]\s*"?([0-9]{1,3})')


class MarketIndexError(RuntimeError):
    """지수 자료가 오류를 돌려줬다. code는 공공데이터포털의 오류 코드다."""

    def __init__(self, message: str, *, code: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class MarketIndexKeyRefused(MarketIndexError):
    """인증키를 받아 주지 않았다 (20 접근 거부, 30 등록되지 않은 키, 31 기한 만료, 32 등록되지 않은 IP)."""


class MarketIndexLimitExceeded(MarketIndexError):
    """요청 한도를 넘었다 (22). 다시 시도하지 않는다."""


class MarketIndexUnexpectedResponse(MarketIndexError):
    """답이 설명에 적힌 모양과 다르다."""


_REFUSALS = {
    "20": (MarketIndexKeyRefused, "접근이 거부됐습니다"),
    "30": (MarketIndexKeyRefused, "등록되지 않은 인증키입니다. 공공데이터포털에서 '금융위원회_지수시세정보'의 "
                                  "활용신청이 되어 있는지 확인해 주세요"),
    "31": (MarketIndexKeyRefused, "인증키의 활용 기간이 끝났습니다"),
    "32": (MarketIndexKeyRefused, "등록되지 않은 IP입니다"),
    "22": (MarketIndexLimitExceeded, "요청 한도를 넘었습니다"),
    "12": (MarketIndexError, "그 주소의 자료가 없거나 폐기됐습니다"),
}


class MarketIndexClient:
    def __init__(self, service_key: str, *, throttle: Throttle, timeout: float = 30, attempts: int = 3,
                 rows_per_page: int = 500, budget: RequestBudget | None = None,
                 fetch: Callable[[str, dict[str, str], float], bytes] = get_bytes,
                 sleep: Callable[[float], None] = time.sleep):
        if not isinstance(service_key, str) or not service_key.strip():
            raise ValueError("인증키가 비어 있습니다")
        if rows_per_page < 1:
            raise ValueError(f"한 쪽의 줄 수는 1 이상이어야 합니다: {rows_per_page!r}")
        self._service_key = service_key.strip()
        self._throttle = throttle
        self._timeout = timeout
        self._attempts = attempts
        self._rows_per_page = rows_per_page
        self._budget = budget          # 요청 수 상한. 없으면 세기만 한다
        self._fetch = fetch
        self._sleep = sleep
        self.requests_made = 0         # 다시 시도한 것도 센다

    def fetch_days(self, name: str, first: date, last: date) -> tuple[IndexDay, ...]:
        """이름이 name인 지수의 first~last(양 끝 포함) 하루 값을 옛 날부터 돌려준다. 없으면 빈 것."""
        for day in (first, last):
            if not isinstance(day, date) or isinstance(day, datetime):
                raise ValueError(f"날짜여야 합니다: {day!r}")
        if first > last:
            raise ValueError(f"첫날({first})이 끝날({last})보다 뒤입니다")
        if not name.strip():
            raise ValueError("지수 이름이 비어 있습니다")
        conditions = {"idxNm": name, "beginBasDt": first.strftime("%Y%m%d"),
                      "endBasDt": (last + timedelta(days=1)).strftime("%Y%m%d")}
        days: dict[date, IndexDay] = {}
        for page in range(1, _MAX_PAGES + 1):
            total, items = self._request_page(conditions, page)
            for item in items:
                index_day = _index_day(item)
                if index_day.name != name or not first <= index_day.day <= last:
                    raise MarketIndexUnexpectedResponse(
                        f"{name} {first}~{last}를 물었는데 다른 것이 왔습니다: {index_day.name} {index_day.day}")
                if days.setdefault(index_day.day, index_day) != index_day:
                    raise MarketIndexUnexpectedResponse(f"{name} {index_day.day}의 값이 서로 다르게 두 번 왔습니다")
            if not items or page * self._rows_per_page >= total:
                return tuple(days[day] for day in sorted(days))
        raise MarketIndexUnexpectedResponse(f"{name} {first}~{last}가 {_MAX_PAGES}쪽을 넘습니다")

    def _request_page(self, conditions: dict[str, str], page: int) -> tuple[int, list[dict]]:
        params = {"serviceKey": self._service_key, "resultType": "json",
                  "numOfRows": str(self._rows_per_page), "pageNo": str(page), **conditions}

        def once() -> tuple[int, list[dict]]:
            if self._budget is not None:
                self._budget.spend()
            self._throttle.wait()
            self.requests_made += 1
            try:
                body = self._fetch(INDEX_URL, params, self._timeout)
            except HttpError as error:
                if _refusal_in(error.body) is None:
                    raise
                # 오류 코드가 든 거절이다. 아래에서 그 글을 읽어 거절로 알린다.
                # 여기서 바로 알리지 않는 것은 원래 오류를 새 오류에 딸려 보내지 않기 위해서다 (http.py와 같은 까닭).
                body = error.body
            return _page_parts(body)

        return call_with_retries(once, attempts=self._attempts, sleep=self._sleep)


def _refusal_in(body: bytes) -> MarketIndexError | None:
    """오류 응답의 글에 든 오류 코드를 읽는다. 코드가 없으면 None."""
    found = _REASON_CODE.search(body.decode("utf-8", errors="replace"))
    if found is None:
        return None
    code = found.group(1)
    kind, said = _REFUSALS.get(code, (MarketIndexError, "오류를 돌려줬습니다"))
    return kind(f"{SOURCE_NAME}: {said} (오류 코드 {code})", code=code)


def _page_parts(body: bytes) -> tuple[int, list[dict]]:
    """답 한 쪽에서 (그 조건의 총 건수, 이 쪽의 줄들)을 꺼낸다."""
    refusal = _refusal_in(body)
    if refusal is not None:
        raise refusal
    try:
        response = json.loads(body.decode("utf-8"))["response"]
        code = response["header"]["resultCode"]
        said = response["header"].get("resultMsg")
        page = response["body"] if code == OK else {}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise MarketIndexUnexpectedResponse(f"{SOURCE_NAME}: 답을 읽을 수 없습니다 (길이 {len(body)})") from None
    if code != OK:
        raise MarketIndexError(f"{SOURCE_NAME}: 오류를 돌려줬습니다 (결과 코드 {code}: {said})", code=str(code))
    total = page.get("totalCount") if isinstance(page, dict) else None
    rows = _rows_in(page.get("items")) if isinstance(page, dict) else None
    if isinstance(total, bool) or not isinstance(total, int) or total < 0 or rows is None:
        raise MarketIndexUnexpectedResponse(f"{SOURCE_NAME}: 총 건수나 줄의 모양이 다릅니다 (총 건수 {total!r})")
    return total, rows


def _rows_in(items: object) -> list[dict] | None:
    """답의 items에서 줄들을 꺼낸다. 한 건도 없을 때의 모양(빈 글, 없음, 빈 목록)은 0건으로 읽는다. 모르는 모양이면 None."""
    if items in (None, ""):
        return []
    rows = items.get("item", []) if isinstance(items, dict) else None
    if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
        return rows
    return None


def _index_day(item: dict) -> IndexDay:
    """답의 한 줄을 지수의 하루 값으로 바꾼다."""
    try:
        return IndexDay(
            name=str(item["idxNm"]), day=datetime.strptime(str(item["basDt"]), "%Y%m%d").date(),
            close=Decimal(str(item["clpr"])), opening=Decimal(str(item["mkp"])),
            high=Decimal(str(item["hipr"])), low=Decimal(str(item["lopr"])),
            volume=_whole_number(item["trqu"]), traded_value=_whole_number(item["trPrc"]))
    except (KeyError, ValueError, InvalidOperation, InvalidIndexDays) as error:
        raise MarketIndexUnexpectedResponse(
            f"{SOURCE_NAME}: 줄을 읽을 수 없습니다 ({type(error).__name__}: {error})") from None


def _whole_number(value: object) -> int:
    number = Decimal(str(value))
    if number != number.to_integral_value():
        raise ValueError(f"정수가 아닙니다: {value!r}")
    return int(number)
