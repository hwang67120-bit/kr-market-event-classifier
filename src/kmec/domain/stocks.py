"""종목 목록 읽기. 뉴스는 이 목록의 종목마다 검색해서 받는다 (configs/stocks.toml).
대화는 이 목록의 이름으로, 사람이 적은 말에서 찾는 종목을 알아낸다 (find_named_stocks).

    [[stocks]]
    code = "000001"
    name = "회사 이름"
    query = "검색어"     # 적지 않으면 회사 이름으로 검색한다
    aliases = ["줄인 이름"]          # 기사 제목이 이 회사를 부르는 줄인 이름들. 없으면 적지 않는다
    lookalikes = ["회사 이름증권"]   # 이 회사 이름이 들어 있지만 다른 회사인 이름들. 없으면 적지 않는다
"""
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# 가정 (공식 문서로 확인하지 못함): 종목 코드는 6자리이고 숫자 또는 영문 대문자다.
STOCK_CODE_PATTERN = re.compile(r"[0-9A-Z]{6}")

# 종목 연관성: 뉴스 제목이 검색한 종목을 어떻게 다루는가 (docs/design.md 23번).
DIRECT = "direct"     # 직접 관련: 제목이 그 회사를 이름으로 부른다
UNKNOWN = "unknown"   # 종목 미확인: 제목에 그 회사의 이름이 없다. 검색에는 걸렸지만 누구의 기사인지 제목으로는 모른다
RELATION_NAMES = {DIRECT: "직접 관련", UNKNOWN: "종목 미확인"}   # 실행 화면에 적는 이름

_MAX_STOCKS = 50   # 종목 하나가 요청 여러 번이므로, 목록이 길면 요청 수 상한에 금방 닿는다
_MIN_ALIAS_LENGTH = 2   # 한 글자짜리 줄인 이름은 아무 제목에나 들어 있다
_STOCK_FIELDS = {"code", "name", "query", "aliases", "lookalikes"}


class InvalidStocks(ValueError):
    """종목 목록 파일이 규칙에 맞지 않는다."""


class NotAListedStock(ValueError):
    """사람이 적은 것이 종목 목록의 종목 하나를 가리키지 않는다."""


@dataclass(frozen=True, slots=True)
class Stock:
    code: str
    name: str
    query: str   # 뉴스를 찾을 때 쓰는 검색어
    lookalikes: tuple[str, ...] = ()   # 비슷한 다른 이름. 예: "현대차"에게 "현대차증권"
    aliases: tuple[str, ...] = ()      # 줄인 이름. 예: "LG에너지솔루션"에게 "LG엔솔"

    @property
    def names(self) -> tuple[str, ...]:
        """기사 제목에서 이 회사를 부르는 이름들: 회사 이름, 검색어, 줄인 이름."""
        return tuple(dict.fromkeys(name for name in (self.name, self.query, *self.aliases) if name))

    def lookalike_in(self, title: str) -> str | None:
        """제목에 든 비슷한 다른 이름. 없으면 None."""
        return next((name for name in self.lookalikes if name in title), None)

    def is_named_in(self, title: str) -> bool:
        """제목이 이 회사를 이름으로 부르는가. 이름이 비슷한 다른 이름 안에만 있으면 아니다."""
        for lookalike in self.lookalikes:
            title = title.replace(lookalike, " ")
        return any(name in title for name in self.names)

    def relation_to(self, title: str) -> str:
        """제목과 이 종목의 종목 연관성. 이름으로 부르면 직접 관련, 아니면 종목 미확인."""
        return DIRECT if self.is_named_in(title) else UNKNOWN


@dataclass(frozen=True, slots=True)
class NamedStocks:
    """사람이 적은 말 하나에서 이름으로 불린 종목들과, 그 이름들을 뺀 나머지 말."""
    stocks: tuple[Stock, ...]   # 종목 목록에 적힌 순서
    rest: str


_HIDDEN = "\0"   # 비슷한 다른 이름이 있던 자리를 덮는 글자. 사람이 적는 말에는 없다


def _typed_name(name: str) -> re.Pattern:
    """사람이 그 이름을 적은 것에 맞는 틀. 띄어쓰기와 영문 대소문자는 가리지 않는다."""
    letters = [re.escape(letter) for letter in name if not letter.isspace()]
    return re.compile(r"\s*".join(letters), re.IGNORECASE)


def _places_naming(stock: Stock, message: str) -> list[tuple[int, int]]:
    """말에서 이 종목을 이름으로 부른 자리들. 비슷한 다른 이름 안에 든 것은 세지 않는다."""
    for lookalike in stock.lookalikes:
        message = _typed_name(lookalike).sub(lambda found: _HIDDEN * len(found.group()), message)
    return [found.span() for name in stock.names for found in _typed_name(name).finditer(message)]


def find_named_stocks(stocks: Sequence[Stock], message: str) -> NamedStocks:
    """사람이 적은 말에서 종목 목록의 종목을 찾고, 그 이름들을 말에서 뺀다.

    제목을 볼 때(Stock.is_named_in)와 달리 띄어쓰기와 영문 대소문자를 가리지 않는다.
    사람은 "삼성 전자", "sk하이닉스"처럼 적기 때문이다.
    """
    named, letters = [], list(message)
    for stock in stocks:
        places = _places_naming(stock, message)
        if places:
            named.append(stock)
        for start, end in places:
            letters[start:end] = " " * (end - start)
    return NamedStocks(tuple(named), " ".join("".join(letters).split()))


def listed_stock(stocks: Sequence[Stock], written: str) -> Stock:
    """이름(회사 이름, 검색어, 줄인 이름)으로 적은 종목 하나. 띄어쓰기와 영문 대소문자는 가리지 않는다.

    적은 것 전체가 종목 하나의 이름이어야 한다. 이름의 한 부분이거나, 다른 말이 섞였거나, 종목이 둘이면 NotAListedStock.
    """
    found = find_named_stocks(stocks, written)
    if len(found.stocks) != 1 or found.rest:
        names = ", ".join(stock.name for stock in stocks)
        raise NotAListedStock(f"종목 목록의 종목 하나가 아닙니다: {written!r}. 쓸 수 있는 것: {names}")
    return found.stocks[0]


def _text(table: dict, name: str, position: int) -> str:
    value = table.get(name)
    if not isinstance(value, str) or not value.strip():
        raise InvalidStocks(f"{position}번째 종목의 {name}이 비어 있습니다")
    return value.strip()


def _name_list(table: dict, field_name: str, position: int) -> tuple[str, ...]:
    """이름들을 적은 목록을 읽는다. 적지 않았으면 빈 목록이다."""
    values = table.get(field_name, [])
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise InvalidStocks(f"{position}번째 종목의 {field_name}는 글자들의 목록이어야 합니다: {values!r}")
    names = tuple(value.strip() for value in values)
    if len(set(names)) != len(names):
        raise InvalidStocks(f"{position}번째 종목의 {field_name}가 겹칩니다: {list(names)}")
    return names


def _aliases(table: dict, names: tuple[str, ...], position: int) -> tuple[str, ...]:
    """줄인 이름에는 이미 찾는 이름이 들어 있으면 안 된다. 들어 있으면 적지 않아도 찾기 때문이다."""
    aliases = _name_list(table, "aliases", position)
    for alias in aliases:
        already_found = (*names, *(other for other in aliases if other != alias))
        if len(alias) < _MIN_ALIAS_LENGTH or any(name in alias for name in already_found):
            raise InvalidStocks(f"{position}번째 종목의 aliases에는 {_MIN_ALIAS_LENGTH}글자 이상이고 "
                                f"다른 이름이 들어 있지 않은 줄인 이름만 적습니다: {alias!r}")
    return aliases


def _lookalikes(table: dict, names: tuple[str, ...], position: int) -> tuple[str, ...]:
    """비슷한 다른 이름은 회사를 부르는 이름을 품고 있어야 한다. 그렇지 않으면 적을 이유가 없다."""
    lookalikes = _name_list(table, "lookalikes", position)
    for lookalike in lookalikes:
        if lookalike in names or not any(name in lookalike for name in names):
            raise InvalidStocks(f"{position}번째 종목의 lookalikes에는 회사 이름이 든 다른 이름만 적습니다: "
                                f"{lookalike!r}")
    return lookalikes


def _stock(table: object, position: int) -> Stock:
    if not isinstance(table, dict) or not set(table) <= _STOCK_FIELDS:
        raise InvalidStocks(f"{position}번째 종목에는 {sorted(_STOCK_FIELDS)}만 적습니다: {table!r}")
    code = _text(table, "code", position)
    if not STOCK_CODE_PATTERN.fullmatch(code):
        raise InvalidStocks(f"{position}번째 종목의 코드는 6자리여야 합니다: {code!r}")
    name = _text(table, "name", position)
    query = _text(table, "query", position) if "query" in table else name
    aliases = _aliases(table, (name, query), position)
    return Stock(code=code, name=name, query=query, aliases=aliases,
                 lookalikes=_lookalikes(table, (name, query, *aliases), position))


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
