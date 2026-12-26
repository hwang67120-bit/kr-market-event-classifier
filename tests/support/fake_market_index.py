"""시험용 가짜 지수 자료. 아래 값은 모두 지어낸 것이고 실제 응답을 옮긴 것이 아니다.

응답의 모양은 공공데이터포털 '금융위원회_지수시세정보'의 설명과, 같은 곳의 주식시세 자료가 준 답의 모양을 따랐다
(숫자가 글자로 오고, 줄이 response.body.items.item 목록에 있다).
"""
import json
from datetime import date, timedelta
from decimal import Decimal

from kmec.collect.http import HttpError
from kmec.collect.market_index import INDEX_URL
from kmec.domain.market_index import IndexDay

SERVICE_KEY = "FakeServiceKey0123456789"   # 지어낸 값


def index_day(name: str, day: date, close: str, *, opening: str | None = None, high: str | None = None,
              low: str | None = None, volume: int = 1000, traded_value: int = 5000) -> IndexDay:
    """지수의 하루 값 하나. 시가, 고가, 저가를 적지 않으면 종가와 같다."""
    return IndexDay(name, day, Decimal(close), Decimal(opening or close), Decimal(high or close),
                    Decimal(low or close), volume, traded_value)


def weekdays(name: str, first: date, last: date, start: str = "1000.00", step: str = "1.00") -> list[IndexDay]:
    """first~last의 평일마다 하루 값 하나. 종가는 start에서 하루에 step씩 오른다."""
    days, close, day = [], Decimal(start), first
    while day <= last:
        if day.weekday() < 5:
            days.append(index_day(name, day, str(close)))
            close += Decimal(step)
        day += timedelta(days=1)
    return days


def item(day: IndexDay) -> dict:
    """자료가 돌려주는 모양의 한 줄."""
    return {"basDt": day.day.strftime("%Y%m%d"), "idxNm": day.name, "idxCsf": "지어낸 분류",
            "clpr": str(day.close), "mkp": str(day.opening), "hipr": str(day.high), "lopr": str(day.low),
            "trqu": str(day.volume), "trPrc": str(day.traded_value), "vs": "0", "fltRt": "0"}


def page_body(items: list[dict], total: int, *, page: int = 1, rows: int = 500) -> bytes:
    return json.dumps({"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE."},
                                    "body": {"numOfRows": rows, "pageNo": page, "totalCount": total,
                                             "items": {"item": items}}}}, ensure_ascii=False).encode("utf-8")


def refusal(code: str, status: int = 403) -> HttpError:
    """인증키를 받아 주지 않을 때 오는 오류. 오류 코드는 딸려 온 글 안에 있다."""
    body = json.dumps({"OpenAPI_ServiceResponse": {"cmmMsgHeader": {
        "errMsg": "지어낸 오류 이름", "returnAuthMsg": "지어낸 오류 글", "returnReasonCode": code}}})
    return HttpError(f"{INDEX_URL} 응답 코드 {status}", status=status, body=body.encode("utf-8"))


class FakeMarketIndex:
    """넣어 둔 하루 값 가운데 이름과 기간이 맞는 것을, 새 날부터 쪽으로 나눠 돌려준다."""

    def __init__(self, days: list[IndexDay] | None = None):
        self.days = days or []
        self.calls: list[dict] = []
        self.scripted: list[bytes | Exception] = []     # 먼저 내보낼 응답이나 오류

    def __call__(self, url: str, params: dict, timeout: float) -> bytes:
        assert url == INDEX_URL
        self.calls.append(dict(params))
        if self.scripted:
            outcome = self.scripted.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        assert params["resultType"] == "json"
        found = [day for day in self.days
                 if day.name == params["idxNm"]
                 and params["beginBasDt"] <= day.day.strftime("%Y%m%d") < params["endBasDt"]]   # 끝날은 빠진다
        found.sort(key=lambda day: day.day, reverse=True)
        rows, page = int(params["numOfRows"]), int(params["pageNo"])
        return page_body([item(day) for day in found[(page - 1) * rows: page * rows]], len(found),
                         page=page, rows=rows)
