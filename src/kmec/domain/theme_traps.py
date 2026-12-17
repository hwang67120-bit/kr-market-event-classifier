"""테마 함정 읽기 (configs/theme_traps_<번호>.toml, docs/design.md 18번).

테마 함정: 답을 미리 아는 지어낸 뉴스 제목. 찾는 테마의 기사(진짜)가 남고,
옆 테마의 기사나 관계없는 기사(가짜)가 걸러지는지 잰다.

    target = "태양광"                  # 찾는 테마. 아래 칸 가운데 하나
    target_words = ["태양광", "솔라"]   # 테마 낱말. 낱말 규칙이 제목에서 찾는 낱말

    [[themes]]                         # 묶음의 칸. 적은 순서대로 프롬프트에 들어간다
    name = "태양광"
    description = "테마 설명"

    [[groups]]                         # 종류와 답이 같은 제목들
    kind = "함정 종류"                  # 종류별로 점수를 따로 낸다
    expect = "keep"                    # keep: 남아야 한다 (진짜) / drop: 걸러져야 한다 (가짜)
                                       # undecided: 답을 정하지 않았다. 점수에 넣지 않고 결과만 본다
    titles = ["지어낸 제목"]
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.themes import InvalidThemes, ThemeBucket, ThemeGroup

KEEP, DROP, UNDECIDED = "keep", "drop", "undecided"

_MAX_TRAPS = 500
_FILE_FIELDS = {"target", "target_words", "themes", "groups"}
_BUCKET_FIELDS = {"name", "description"}
_GROUP_FIELDS = {"kind", "expect", "titles"}


class InvalidThemeTraps(ValueError):
    """테마 함정 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class ThemeTrap:
    title: str
    kind: str
    expect: str   # KEEP, DROP, UNDECIDED 가운데 하나

    @property
    def is_decided(self) -> bool:
        """답을 정해 둔 함정인가. 답을 정하지 않은 함정은 점수에 넣지 않는다."""
        return self.expect != UNDECIDED

    @property
    def should_be_kept(self) -> bool:
        return self.expect == KEEP


@dataclass(frozen=True, slots=True)
class ThemeTrapSet:
    """테마 함정 한 벌: 찾는 테마, 그 테마가 든 묶음, 함정들."""
    target: str                     # 찾는 테마의 이름
    target_words: tuple[str, ...]   # 테마 낱말
    group: ThemeGroup
    traps: tuple[ThemeTrap, ...]    # 파일에 적힌 순서

    @property
    def target_bucket(self) -> ThemeBucket:
        return self.group.bucket(self.target)

    @property
    def sibling_buckets(self) -> tuple[ThemeBucket, ...]:
        return self.group.siblings_of(self.target)

    def count(self, expect: str) -> int:
        return sum(trap.expect == expect for trap in self.traps)


def _require_text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidThemeTraps(f"{what}이 비어 있습니다: {value!r}")
    return value


def _require_table(table: object, fields: set[str], what: str) -> dict:
    if not isinstance(table, dict) or set(table) != fields:
        raise InvalidThemeTraps(f"{what}에는 {sorted(fields)}를 모두, 이것만 적습니다: {table!r}")
    return table


def _require_list(value: object, what: str) -> list:
    if not isinstance(value, list) or not value:
        raise InvalidThemeTraps(f"{what}은 하나 이상 든 목록이어야 합니다: {value!r}")
    return value


def _group(tables: object) -> ThemeGroup:
    buckets = []
    for position, table in enumerate(_require_list(tables, "[[themes]]"), start=1):
        table = _require_table(table, _BUCKET_FIELDS, f"{position}번째 칸")
        buckets.append(ThemeBucket(table["name"], table["description"]))
    return ThemeGroup(tuple(buckets))


def _traps_of(table: object, position: int) -> list[ThemeTrap]:
    """[[groups]] 하나에 든 함정들."""
    where = f"{position}번째 [[groups]]"
    table = _require_table(table, _GROUP_FIELDS, where)
    kind = _require_text(table["kind"], f"{where}의 kind").strip()
    if table["expect"] not in (KEEP, DROP, UNDECIDED):
        raise InvalidThemeTraps(
            f"{where}의 expect는 {KEEP!r}, {DROP!r}, {UNDECIDED!r} 가운데 하나여야 합니다: {table['expect']!r}"
        )
    # 제목은 적힌 그대로 재야 하므로 앞뒤 빈칸도 다듬지 않는다.
    return [ThemeTrap(_require_text(title, f"{where}의 제목"), kind, table["expect"])
            for title in _require_list(table["titles"], f"{where}의 titles")]


def _require_no_repeated_title(traps: list[ThemeTrap]) -> None:
    seen: set[str] = set()
    for trap in traps:
        if trap.title in seen:
            raise InvalidThemeTraps(f"같은 제목이 두 번 있습니다: {trap.title!r}")
        seen.add(trap.title)


def load_theme_traps(path: Path) -> ThemeTrapSet:
    with open(path, "rb") as handle:
        content = _require_table(tomllib.load(handle), _FILE_FIELDS, "테마 함정 파일")
    try:
        group = _group(content["themes"])
    except InvalidThemes as error:
        raise InvalidThemeTraps(str(error)) from None
    target = content["target"]
    if target not in group.names:
        raise InvalidThemeTraps(f"target은 칸 가운데 하나여야 합니다: {target!r} (있는 칸: {list(group.names)})")
    words = tuple(_require_text(word, "테마 낱말")
                  for word in _require_list(content["target_words"], "target_words"))
    traps = [trap
             for position, table in enumerate(_require_list(content["groups"], "[[groups]]"), start=1)
             for trap in _traps_of(table, position)]
    if len(traps) > _MAX_TRAPS:
        raise InvalidThemeTraps(f"함정은 {_MAX_TRAPS}개까지입니다: {len(traps)}개")
    _require_no_repeated_title(traps)
    return ThemeTrapSet(target, words, group, tuple(traps))
