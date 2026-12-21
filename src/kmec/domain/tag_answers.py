"""태그 정답: 실제 뉴스 제목에 사람이 매겨 둔 태그와 사건의 종류 (docs/design.md 23번).

태그를 붙이는 방식들을 같은 정답으로 견주어 재려고 둔다. 모델의 답을 보기 전에 매긴 것이다.
저장소에는 문서 번호와 정답만 둔다. 받은 뉴스 제목은 옮겨 적지 않는다.

    version = 1
    tag_set = "4cfe5b8bef88"          # 정답을 매길 때의 태그 묶음 지문
    [[answers]]
    doc = "news:000001:abcdef"        # 문서 번호
    required = ["에너지/태양광"]      # 꼭 붙어야 하는 태그
    allowed = ["에너지/풍력"]         # 붙어도 되고 안 붙어도 되는 태그 (틀림으로도 놓침으로도 세지 않는다)
    events = ["contract", "other"]    # 맞다고 보는 사건의 종류 (범주 키). 첫째가 대표다

태그는 "상위 태그/세부 태그"로 적는다. 상위 태그만 적으면 상위 태그만 매긴 것이다.
세부 태그까지 적은 태그는 그 상위 태그도 함께 매긴 것으로 본다.
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.categories import CategorySet
from kmec.domain.tags import InvalidTags, Tag, TagSet, uppers_of

_ANSWER_FIELDS = {"doc", "required", "allowed", "events"}


class InvalidTagAnswers(ValueError):
    """태그 정답 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class TagAnswer:
    doc_id: str
    required: frozenset[Tag]   # 꼭 붙어야 하는 태그
    allowed: frozenset[Tag]    # 붙어도 되고 안 붙어도 되는 태그
    events: tuple[str, ...]    # 맞다고 보는 사건의 종류 (범주 키)

    def __post_init__(self) -> None:
        if self.required & self.allowed:
            raise InvalidTagAnswers(f"{self.doc_id}: 같은 태그가 required와 allowed에 함께 있습니다")
        if not self.events:
            raise InvalidTagAnswers(f"{self.doc_id}: events에 사건의 종류가 하나 이상 있어야 합니다")

    @property
    def required_uppers(self) -> frozenset[str]:
        return uppers_of(self.required)

    @property
    def allowed_uppers(self) -> frozenset[str]:
        """붙어도 틀림으로 세지 않는 상위 태그. 꼭 붙어야 하는 것은 들어 있지 않다."""
        return uppers_of(self.allowed) - self.required_uppers

    @property
    def required_details(self) -> frozenset[Tag]:
        """꼭 붙어야 하는 태그 가운데 세부 태그까지 적은 것."""
        return frozenset(tag for tag in self.required if tag.detail)

    @property
    def allowed_details(self) -> frozenset[Tag]:
        return frozenset(tag for tag in self.allowed if tag.detail)


@dataclass(frozen=True, slots=True)
class TagAnswers:
    version: int
    answers: tuple[TagAnswer, ...]


def _tags(names: object, tag_set: TagSet, doc_id: str, field: str) -> frozenset[Tag]:
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise InvalidTagAnswers(f"{doc_id}: {field}는 태그 이름의 목록이어야 합니다: {names!r}")
    try:
        return frozenset(tag_set.parse(name) for name in names)
    except InvalidTags as error:
        raise InvalidTagAnswers(f"{doc_id}: {error}") from None


def _answer(table: object, tag_set: TagSet, categories: CategorySet) -> TagAnswer:
    if not isinstance(table, dict) or set(table) != _ANSWER_FIELDS or not isinstance(table["doc"], str):
        raise InvalidTagAnswers(f"정답 하나에는 {sorted(_ANSWER_FIELDS)}를 적습니다: {table!r}")
    doc_id, events = table["doc"], table["events"]
    if not isinstance(events, list) or not all(isinstance(key, str) and key in categories for key in events):
        raise InvalidTagAnswers(f"{doc_id}: events는 범주 키의 목록이어야 합니다: {events!r}")
    return TagAnswer(doc_id, _tags(table["required"], tag_set, doc_id, "required"),
                     _tags(table["allowed"], tag_set, doc_id, "allowed"), tuple(events))


def load_tag_answers(path: Path, tag_set: TagSet, categories: CategorySet) -> TagAnswers:
    """태그 정답 파일을 읽는다. 정답을 매길 때의 태그 묶음이 지금의 것과 다르면 오류."""
    try:
        with open(path, "rb") as handle:
            content = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidTagAnswers(f"태그 정답 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidTagAnswers(f"태그 정답 파일을 읽을 수 없습니다: {path} ({error})") from None
    if set(content) != {"version", "tag_set", "answers"} or not isinstance(content["answers"], list):
        raise InvalidTagAnswers(f"태그 정답 파일에는 version, tag_set, [[answers]]만 있어야 합니다: {sorted(content)}")
    if content["tag_set"] != tag_set.fingerprint:
        raise InvalidTagAnswers(
            f"정답을 매길 때의 태그 묶음({content['tag_set']})이 지금의 태그 묶음({tag_set.fingerprint})과 다릅니다. "
            "태그의 이름이나 설명을 고쳤으면 정답도 다시 봐야 합니다")
    answers = tuple(_answer(table, tag_set, categories) for table in content["answers"])
    doc_ids = [answer.doc_id for answer in answers]
    if not answers or len(set(doc_ids)) != len(doc_ids):
        raise InvalidTagAnswers("정답이 하나도 없거나, 같은 문서가 두 번 있습니다")
    return TagAnswers(content["version"], answers)
