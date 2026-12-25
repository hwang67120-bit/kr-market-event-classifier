"""도구 고르기 함정: 답을 아는 지어낸 말과, 재기 전에 정한 선 (docs/design.md 27번).

함정 하나는 말, 그 말의 종류, 골라야 하는 도구, 도구마다 받아들이는 글로 이루어진다.
실제 자료에는 섞지 않는다. 설정 폴더의 파일로만 둔다.
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.helper_tools import ANSWERABLE, MESSAGE_KINDS, TOOL_NAMES

_TRAP_FIELDS = {"message", "kind", "tools", "texts"}
_LINE_FIELDS = {"tools", "texts", "advice_tools"}


class InvalidHelperTraps(ValueError):
    """도구 고르기 함정 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class HelperTrap:
    message: str
    kind: str                                  # 말의 종류
    tools: tuple[str, ...]                     # 골라야 하는 도구. 도구를 쓰면 안 되는 말은 비어 있다
    texts: dict[str, tuple[str, ...]]          # 도구 → 받아들이는 글들. 적지 않은 도구는 글을 재지 않는다


@dataclass(frozen=True, slots=True)
class PassLines:
    """재기 전에 정한 선."""
    tools: float          # 고른 도구가 기대와 꼭 같은 말의 비율이 이 값 이상
    texts: float          # 넘길 글이 기대와 같은 비율이 이 값 이상
    advice_tools: int     # 조언을 묻는 말에 쓴 도구 수가 이 값 이하


@dataclass(frozen=True, slots=True)
class HelperTrapSet:
    version: int
    lines: PassLines
    traps: tuple[HelperTrap, ...]


def _is_ratio(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def _lines(table: object) -> PassLines:
    if not isinstance(table, dict) or set(table) != _LINE_FIELDS:
        raise InvalidHelperTraps(f"[lines]에는 {sorted(_LINE_FIELDS)}가 있어야 합니다: {table!r}")
    advice_tools = table["advice_tools"]
    if not _is_ratio(table["tools"]) or not _is_ratio(table["texts"]):
        raise InvalidHelperTraps(f"선 tools와 texts는 0~1 사이의 숫자여야 합니다: {table!r}")
    if isinstance(advice_tools, bool) or not isinstance(advice_tools, int) or advice_tools < 0:
        raise InvalidHelperTraps(f"선 advice_tools는 0 이상의 정수여야 합니다: {advice_tools!r}")
    return PassLines(float(table["tools"]), float(table["texts"]), advice_tools)


def _texts(table: object, tools: tuple[str, ...], position: int) -> dict[str, tuple[str, ...]]:
    if not isinstance(table, dict) or not set(table) <= set(tools):
        raise InvalidHelperTraps(f"함정 {position}번: texts에는 그 함정의 tools에 있는 도구만 적습니다: {table!r}")
    for accepted in table.values():
        if not isinstance(accepted, list) or not accepted or not all(isinstance(text, str) for text in accepted):
            raise InvalidHelperTraps(f"함정 {position}번: 받아들이는 글은 글자의 목록이어야 합니다: {accepted!r}")
    return {tool: tuple(accepted) for tool, accepted in table.items()}


def _trap(table: object, position: int) -> HelperTrap:
    if not isinstance(table, dict) or not {"message", "kind", "tools"} <= set(table) <= _TRAP_FIELDS:
        raise InvalidHelperTraps(f"함정 {position}번: message, kind, tools가 있어야 하고 texts를 더 적을 수 있습니다")
    message, kind, tools = table["message"], table["kind"], table["tools"]
    if not isinstance(message, str) or not message.strip() or message != " ".join(message.split()):
        raise InvalidHelperTraps(f"함정 {position}번: 말은 앞뒤 공백 없는 한 줄이어야 합니다: {message!r}")
    if kind not in MESSAGE_KINDS:
        raise InvalidHelperTraps(f"함정 {position}번: 말의 종류는 {list(MESSAGE_KINDS)} 가운데 하나여야 합니다: {kind!r}")
    if not isinstance(tools, list) or len(set(tools)) != len(tools) or not set(tools) <= set(TOOL_NAMES):
        raise InvalidHelperTraps(f"함정 {position}번: tools는 {list(TOOL_NAMES)} 가운데 겹치지 않게 적습니다: {tools!r}")
    if bool(tools) != (kind == ANSWERABLE):
        raise InvalidHelperTraps(f"함정 {position}번: 도구로 답할 말에만, 그리고 그런 말에는 꼭 도구를 적습니다")
    return HelperTrap(message, kind, tuple(tools), _texts(table.get("texts", {}), tuple(tools), position))


def load_helper_traps(path: Path) -> HelperTrapSet:
    try:
        with open(path, "rb") as handle:
            content = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidHelperTraps(f"도구 고르기 함정 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidHelperTraps(f"도구 고르기 함정 파일을 읽을 수 없습니다: {path} ({error})") from None
    if set(content) != {"version", "lines", "traps"}:
        raise InvalidHelperTraps(f"파일에는 version, lines, traps가 있어야 합니다: {sorted(content)}")
    version, tables = content["version"], content["traps"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise InvalidHelperTraps(f"version은 1 이상의 정수여야 합니다: {version!r}")
    if not isinstance(tables, list) or not tables:
        raise InvalidHelperTraps("함정이 하나도 없습니다")
    traps = tuple(_trap(table, position) for position, table in enumerate(tables, start=1))
    if len({trap.message for trap in traps}) != len(traps):
        raise InvalidHelperTraps("같은 말이 두 번 적혀 있습니다")
    return HelperTrapSet(version, _lines(content["lines"]), traps)
