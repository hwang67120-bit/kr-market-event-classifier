"""실제 제목 함정 읽기 (configs/real_title_traps_<번호>.toml, docs/design.md 20번).

실제 제목 함정: 받은 실제 뉴스 제목에 사람이 정답 칸을 매겨 둔 것.
지어낸 제목(테마 함정)과 달리 관계없는 제목이 대부분이라, 관계없는 제목을 테마 칸으로 끌어오지 않는지 잴 수 있다.
받은 제목은 저장소에 올리지 않으므로 이 파일에는 문서 번호와 정답 칸만 적는다. 제목은 잴 때 DB에서 읽는다.

    themes_from_traps = 1        # 칸을 읽어 올 테마 함정의 번호 (configs/theme_traps_<번호>.toml)

    [[groups]]                   # 쪽과 정답이 같은 문서들
    part = "seen"                # seen: 보는 쪽. 프롬프트를 고칠 때 틀린 것을 들여다본다
                                 # unseen: 안 보는 쪽. 고칠 때 들여다보지 않고 재기만 한다
    answer = "태양광"             # 정답 칸의 이름. 칸 가운데 하나이거나 "관계없음"
                                 # "undecided": 답을 정하지 않았다. 점수에 넣지 않고 결과만 본다
    doc_ids = ["news:000001:0123456789abcdef"]
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

SEEN, UNSEEN = "seen", "unseen"
PARTS = (SEEN, UNSEEN)
UNDECIDED = "undecided"

_MAX_TRAPS = 5000
_FILE_FIELDS = {"themes_from_traps", "groups"}
_GROUP_FIELDS = {"part", "answer", "doc_ids"}


class InvalidRealTitleTraps(ValueError):
    """실제 제목 함정 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class RealTitleTrap:
    doc_id: str
    part: str     # SEEN, UNSEEN 가운데 하나
    answer: str   # 정답 칸의 이름, 또는 UNDECIDED

    @property
    def is_decided(self) -> bool:
        """답을 정해 둔 함정인가. 답을 정하지 않은 함정은 점수에 넣지 않는다."""
        return self.answer != UNDECIDED


@dataclass(frozen=True, slots=True)
class RealTitleTrapSet:
    """실제 제목 함정 한 벌."""
    themes_from_traps: int             # 칸을 읽어 올 테마 함정의 번호
    traps: tuple[RealTitleTrap, ...]   # 파일에 적힌 순서

    def of_part(self, part: str) -> tuple[RealTitleTrap, ...]:
        return tuple(trap for trap in self.traps if trap.part == part)

    @property
    def answers(self) -> tuple[str, ...]:
        """파일에 나온 정답들. 처음 나온 순서."""
        return tuple(dict.fromkeys(trap.answer for trap in self.traps))


def _require_table(table: object, fields: set[str], what: str) -> dict:
    if not isinstance(table, dict) or set(table) != fields:
        raise InvalidRealTitleTraps(f"{what}에는 {sorted(fields)}를 모두, 이것만 적습니다: {table!r}")
    return table


def _require_list(value: object, what: str) -> list:
    if not isinstance(value, list) or not value:
        raise InvalidRealTitleTraps(f"{what}은 하나 이상 든 목록이어야 합니다: {value!r}")
    return value


def _require_text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise InvalidRealTitleTraps(f"{what}은 앞뒤 빈칸이 없는 글자여야 합니다: {value!r}")
    return value


def _traps_of(table: object, position: int) -> list[RealTitleTrap]:
    """[[groups]] 하나에 든 함정들."""
    where = f"{position}번째 [[groups]]"
    table = _require_table(table, _GROUP_FIELDS, where)
    if table["part"] not in PARTS:
        raise InvalidRealTitleTraps(f"{where}의 part는 {SEEN!r}, {UNSEEN!r} 가운데 하나여야 합니다: {table['part']!r}")
    answer = _require_text(table["answer"], f"{where}의 answer")
    return [RealTitleTrap(_require_text(doc_id, f"{where}의 문서 번호"), table["part"], answer)
            for doc_id in _require_list(table["doc_ids"], f"{where}의 doc_ids")]


def _require_no_repeated_document(traps: list[RealTitleTrap]) -> None:
    seen: set[str] = set()
    for trap in traps:
        if trap.doc_id in seen:
            raise InvalidRealTitleTraps(f"같은 문서 번호가 두 번 있습니다: {trap.doc_id!r}")
        seen.add(trap.doc_id)


def load_real_title_traps(path: Path) -> RealTitleTrapSet:
    with open(path, "rb") as handle:
        content = _require_table(tomllib.load(handle), _FILE_FIELDS, "실제 제목 함정 파일")
    number = content["themes_from_traps"]
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise InvalidRealTitleTraps(f"themes_from_traps는 1 이상의 정수여야 합니다: {number!r}")
    traps = [trap
             for position, table in enumerate(_require_list(content["groups"], "[[groups]]"), start=1)
             for trap in _traps_of(table, position)]
    if len(traps) > _MAX_TRAPS:
        raise InvalidRealTitleTraps(f"함정은 {_MAX_TRAPS}개까지입니다: {len(traps)}개")
    _require_no_repeated_document(traps)
    return RealTitleTrapSet(number, tuple(traps))


def require_answers_in(trap_set: RealTitleTrapSet, choices: tuple[str, ...]) -> None:
    """정답이 모두 고를 수 있는 칸(또는 UNDECIDED)인지 본다."""
    unknown = [answer for answer in trap_set.answers if answer != UNDECIDED and answer not in choices]
    if unknown:
        raise InvalidRealTitleTraps(f"칸에 없는 정답이 있습니다: {unknown} (있는 칸: {list(choices)})")
