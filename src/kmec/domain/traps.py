"""함정 자료 읽기 (configs/news_traps.toml).

함정: 답을 미리 아는 지어낸 뉴스 제목. 뉴스 정제에 넣어 보고, 남아야 할 것(진짜)이 남고
걸러져야 할 것(가짜)이 걸러지는지 잰다.

    [[traps]]
    stock = "000001"      # 이 종목을 검색해서 나온 기사인 것처럼 넣는다
    title = "지어낸 제목"
    expect = "keep"       # keep: 남아야 한다 (진짜) / drop: 걸러져야 한다 (가짜)
    kind = "함정 종류"     # 종류별로 점수를 따로 낸다
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.stocks import STOCK_CODE_PATTERN

KEEP, DROP = "keep", "drop"

_MAX_TRAPS = 500
_TRAP_FIELDS = {"stock", "title", "expect", "kind"}


class InvalidTraps(ValueError):
    """함정 자료 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Trap:
    stock_code: str
    title: str
    should_be_kept: bool   # 정제를 거친 뒤 문서로 남아야 하는가
    kind: str


def _trap(table: object, position: int) -> Trap:
    if not isinstance(table, dict) or set(table) != _TRAP_FIELDS:
        raise InvalidTraps(f"{position}번째 함정에는 {sorted(_TRAP_FIELDS)}를 모두, 이것만 적습니다: {table!r}")
    for name in sorted(_TRAP_FIELDS):
        if not isinstance(table[name], str) or not table[name]:
            raise InvalidTraps(f"{position}번째 함정의 {name}이 비어 있습니다")
    if not STOCK_CODE_PATTERN.fullmatch(table["stock"]):
        raise InvalidTraps(f"{position}번째 함정의 종목 코드는 6자리여야 합니다: {table['stock']!r}")
    if table["expect"] not in (KEEP, DROP):
        raise InvalidTraps(f"{position}번째 함정의 expect는 {KEEP!r}나 {DROP!r}여야 합니다: {table['expect']!r}")
    kind = table["kind"].strip()
    if not kind:
        raise InvalidTraps(f"{position}번째 함정의 kind가 비어 있습니다")
    # 제목은 받은 그대로 넣어야 하므로 앞뒤 공백도 다듬지 않는다.
    return Trap(stock_code=table["stock"], title=table["title"],
                should_be_kept=table["expect"] == KEEP, kind=kind)


def load_traps(path: Path) -> tuple[Trap, ...]:
    """함정을 파일에 적힌 순서대로 돌려준다."""
    with open(path, "rb") as handle:
        content = tomllib.load(handle)
    tables = content.get("traps")
    if set(content) != {"traps"} or not isinstance(tables, list):
        raise InvalidTraps(f"함정 자료 파일에는 [[traps]]만 있어야 합니다: {sorted(content)}")
    if not 1 <= len(tables) <= _MAX_TRAPS:
        raise InvalidTraps(f"함정은 1~{_MAX_TRAPS}개여야 합니다: {len(tables)}개")
    traps = [_trap(table, position) for position, table in enumerate(tables, start=1)]
    seen: set[tuple[str, str]] = set()
    for position, trap in enumerate(traps, start=1):
        if (trap.stock_code, trap.title) in seen:
            raise InvalidTraps(f"{position}번째 함정이 앞의 것과 같습니다: {trap.title!r}")
        seen.add((trap.stock_code, trap.title))
    return tuple(traps)
