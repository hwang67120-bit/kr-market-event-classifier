"""견본 공시: 인증키 없이 한 바퀴를 돌려 보기 위한, 지어낸 공시 목록.

DemoDartClient는 DartClient와 같은 모양(fetch_day, requests_made)이다.
그래서 수집 코드는 DART에서 받는지 견본에서 받는지 몰라도 된다. 인터넷을 쓰지 않는다.
"""
import re
import tomllib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from kmec.collect.dart import DayResult

_MARKETS = ("Y", "K")           # Y = 유가증권, K = 코스닥
_CORP_CODE = re.compile(r"[0-9]{8}")
_MAX_FILING_NUMBER = 999_999    # 접수번호의 뒤 6자리에 들어가야 한다

_COMPANY_FIELDS = {"name", "stock_code", "corp_code", "market"}
_FILING_FIELDS = {"no", "day", "company", "title"}


class InvalidDemoFilings(ValueError):
    """견본 공시 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class DemoFilings:
    """견본 공시 전부. 한 건의 모양은 DART 공시 목록의 한 건과 같다."""
    by_day_and_market: dict[tuple[date, str], tuple[dict, ...]]

    @property
    def first_day(self) -> date:
        return min(day for day, _ in self.by_day_and_market)

    @property
    def last_day(self) -> date:
        return max(day for day, _ in self.by_day_and_market)

    @property
    def total(self) -> int:
        return sum(len(items) for items in self.by_day_and_market.values())

    def on(self, day: date, market: str) -> tuple[dict, ...]:
        return self.by_day_and_market.get((day, market), ())


class DemoDartClient:
    """DART 대신 견본 공시에서 하루 치 목록을 꺼내 준다."""

    def __init__(self, filings: DemoFilings):
        self._filings = filings
        self.requests_made = 0

    def fetch_day(self, day: date, corp_cls: str) -> DayResult:
        self.requests_made += 1
        items = self._filings.on(day, corp_cls)
        return DayResult(items=items, reported_total=len(items))


# ── 파일 읽기 ─────────────────────────────────────────────────────────────────

def _is_text(value: object) -> bool:
    return isinstance(value, str)


def _require_fields(entry: object, fields: set[str], what: str) -> dict:
    if not isinstance(entry, dict) or set(entry) != fields:
        found = sorted(entry) if isinstance(entry, dict) else entry
        raise InvalidDemoFilings(f"{what}에는 {sorted(fields)}가 있어야 합니다: {found!r}")
    return entry


def _read_companies(entries: object) -> dict[str, dict]:
    if not isinstance(entries, list) or not entries:
        raise InvalidDemoFilings("companies는 비어 있지 않은 목록이어야 합니다")
    companies: dict[str, dict] = {}
    for entry in entries:
        company = _require_fields(entry, _COMPANY_FIELDS, "회사")
        name = company["name"]
        if not _is_text(name) or not name.strip():
            raise InvalidDemoFilings(f"회사 이름이 비어 있습니다: {name!r}")
        if name in companies:
            raise InvalidDemoFilings(f"같은 회사가 두 번 나옵니다: {name}")
        if not _is_text(company["stock_code"]):
            raise InvalidDemoFilings(f"{name}: stock_code는 글자여야 합니다 (없으면 빈 글자)")
        if not _is_text(company["corp_code"]) or not _CORP_CODE.fullmatch(company["corp_code"]):
            raise InvalidDemoFilings(f"{name}: corp_code는 숫자 8자리여야 합니다")
        if company["market"] not in _MARKETS:
            raise InvalidDemoFilings(f"{name}: market은 {list(_MARKETS)} 중 하나여야 합니다")
        companies[name] = company
    return companies


def _dart_item(company: dict, number: int, day: date, title: str) -> dict:
    """DART 공시 목록의 한 건과 같은 모양으로 만든다."""
    return {
        "corp_cls": company["market"],
        "corp_name": company["name"],
        "corp_code": company["corp_code"],
        "stock_code": company["stock_code"],
        "report_nm": title,
        "rcept_no": f"{day:%Y%m%d}{number:06d}",
        "flr_nm": company["name"],
        "rcept_dt": f"{day:%Y%m%d}",
        "rm": "",
    }


def _read_filing(entry: object, companies: dict[str, dict]) -> tuple[int, date, dict]:
    """공시 한 줄을 검사하고 (no, 날짜, DART 모양의 한 건)을 돌려준다."""
    filing = _require_fields(entry, _FILING_FIELDS, "공시")
    number, day, title = filing["no"], filing["day"], filing["title"]
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= _MAX_FILING_NUMBER:
        raise InvalidDemoFilings(f"no는 1~{_MAX_FILING_NUMBER} 사이의 정수여야 합니다: {number!r}")
    if not isinstance(day, date) or isinstance(day, datetime):
        raise InvalidDemoFilings(f"공시 {number}: day는 날짜(예: 2026-12-07)여야 합니다: {day!r}")
    if not _is_text(title) or not title.strip():
        raise InvalidDemoFilings(f"공시 {number}: title이 비어 있습니다")
    company = companies.get(filing["company"])
    if company is None:
        raise InvalidDemoFilings(f"공시 {number}: companies에 없는 회사입니다: {filing['company']!r}")
    return number, day, _dart_item(company, number, day, title)


def load_demo_filings(path: Path) -> DemoFilings:
    with open(path, "rb") as handle:
        table = tomllib.load(handle)
    unknown = set(table) - {"companies", "filings"}
    if unknown:
        raise InvalidDemoFilings(f"모르는 항목이 있습니다: {sorted(unknown)}")
    companies = _read_companies(table.get("companies"))
    entries = table.get("filings")
    if not isinstance(entries, list) or not entries:
        raise InvalidDemoFilings("filings는 비어 있지 않은 목록이어야 합니다")

    seen_numbers: set[int] = set()
    grouped: dict[tuple[date, str], list[dict]] = {}
    for entry in entries:
        number, day, item = _read_filing(entry, companies)
        if number in seen_numbers:
            raise InvalidDemoFilings(f"no가 겹칩니다: {number}")
        seen_numbers.add(number)
        grouped.setdefault((day, item["corp_cls"]), []).append(item)
    return DemoFilings({key: tuple(items) for key, items in grouped.items()})
