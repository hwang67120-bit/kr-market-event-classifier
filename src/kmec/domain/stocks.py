"""종목 목록 읽기. 뉴스는 이 목록의 종목마다 검색해서 받는다 (configs/stocks.toml).

    [[stocks]]
    code = "000001"
    name = "회사 이름"
    query = "검색어"     # 적지 않으면 회사 이름으로 검색한다
"""
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

# 가정 (공식 문서로 확인하지 못함): 종목 코드는 6자리이고 숫자 또는 영문 대문자다.
STOCK_CODE_PATTERN = re.compile(r"[0-9A-Z]{6}")

_MAX_STOCKS = 50   # 종목 하나가 요청 여러 번이므로, 목록이 길면 요청 수 상한에 금방 닿는다
_STOCK_FIELDS = {"code", "name", "query"}


class InvalidStocks(ValueError):
    """종목 목록 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Stock:
    code: str
    name: str
    query: str   # 뉴스를 찾을 때 쓰는 검색어


def _text(table: dict, name: str, position: int) -> str:
    value = table.get(name)
    if not isinstance(value, str) or not value.strip():
        raise InvalidStocks(f"{position}번째 종목의 {name}이 비어 있습니다")
    return value.strip()


def _stock(table: object, position: int) -> Stock:
    if not isinstance(table, dict) or not set(table) <= _STOCK_FIELDS:
        raise InvalidStocks(f"{position}번째 종목에는 {sorted(_STOCK_FIELDS)}만 적습니다: {table!r}")
    code = _text(table, "code", position)
    if not STOCK_CODE_PATTERN.fullmatch(code):
        raise InvalidStocks(f"{position}번째 종목의 코드는 6자리여야 합니다: {code!r}")
    name = _text(table, "name", position)
    query = _text(table, "query", position) if "query" in table else name
    return Stock(code=code, name=name, query=query)


def _require_no_repeats(stocks: list[Stock], field_name: str) -> None:
    values = [getattr(stock, field_name) for stock in stocks]
    repeated = sorted({value for value in values if values.count(value) > 1})
    if repeated:
        raise InvalidStocks(f"종목 목록에서 {field_name}이 겹칩니다: {repeated}")


def load_stocks(path: Path) -> tuple[Stock, ...]:
    """종목 목록을 파일에 적힌 순서대로 돌려준다."""
    with open(path, "rb") as handle:
        content = tomllib.load(handle)
    tables = content.get("stocks")
    if set(content) != {"stocks"} or not isinstance(tables, list):
        raise InvalidStocks(f"종목 목록 파일에는 [[stocks]]만 있어야 합니다: {sorted(content)}")
    if not 1 <= len(tables) <= _MAX_STOCKS:
        raise InvalidStocks(f"종목은 1~{_MAX_STOCKS}개여야 합니다: {len(tables)}개")
    stocks = [_stock(table, position) for position, table in enumerate(tables, start=1)]
    _require_no_repeats(stocks, "code")
    _require_no_repeats(stocks, "query")   # 검색어가 같으면 같은 요청을 두 번 보내게 된다
    return tuple(stocks)
