"""태그: 뉴스 제목이 다루는 산업과 주제에 붙이는 이름표 (docs/design.md 23번, configs/tags.toml).

두 층이다. 상위 태그(넓은 산업) 아래에 세부 태그(좁은 주제)가 있다.
제목 하나에 태그를 여러 개 붙일 수 있고, 하나도 붙지 않을 수도 있다.
상위 태그에는 맞는데 세부 태그에는 맞는 것이 없으면 상위 태그만 붙인다 (Tag의 detail이 빈 글자).

    version = 1
    [[uppers]]
    name = "에너지"
    description = "전기를 만드는 일과 그 연료"
    words = ["에너지"]              # 이 태그를 가리키는 낱말
    [[uppers.details]]
    name = "태양광"
    description = "태양광 발전"
    words = ["태양광", "태양전지"]
"""
import hashlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

TAG_METHODS = ("A", "B", "C", "D", "E", "F")   # 태그를 붙이는 방식. 무엇을 하는 방식인지는 kmec.label.tag_llm 에 있다
UPPER_ONLY = ""        # Tag.detail에 적는 값: 상위 태그만 붙었고 세부 태그는 없다
TAG_SEPARATOR = "/"    # 글로 적을 때 상위 태그와 세부 태그 사이에 두는 글자. 예: "에너지/태양광"
WORD_SEPARATOR = "|"   # 낱말의 지문을 낼 때 낱말 사이에 두는 글자

_MIN_UPPERS = 2
_ASCII_WORD = re.compile(r"[A-Za-z0-9 ]+")
_UPPER_FIELDS = {"name", "description", "words", "details"}
_DETAIL_FIELDS = {"name", "description", "words"}


class InvalidTags(ValueError):
    """태그 설정이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True, order=True)
class Tag:
    """문서 하나에 붙는 태그 하나. 세부 태그가 없으면 detail이 UPPER_ONLY다."""
    upper: str
    detail: str = UPPER_ONLY

    def __str__(self) -> str:
        return self.upper if self.detail == UPPER_ONLY else f"{self.upper}{TAG_SEPARATOR}{self.detail}"


def _require_one_line(text: object, what: str) -> str:
    if not isinstance(text, str) or not text or text != text.strip() or "\n" in text:
        raise InvalidTags(f"{what}은 앞뒤 빈칸이 없는 한 줄짜리 글자여야 합니다: {text!r}")
    return text


def _require_words(words: object, owner: str) -> tuple[str, ...]:
    if not isinstance(words, (list, tuple)) or not words:
        raise InvalidTags(f"{owner}의 words에는 낱말이 하나 이상 있어야 합니다: {words!r}")
    for word in words:
        _require_one_line(word, f"{owner}의 낱말")
    if len(set(words)) != len(words):
        raise InvalidTags(f"{owner}의 words에 같은 낱말이 두 번 있습니다: {list(words)}")
    return tuple(words)


@dataclass(frozen=True, slots=True)
class DetailTag:
    name: str
    description: str        # 프롬프트(모델에게 주는 지시문)에 한 줄로 들어간다
    words: tuple[str, ...]  # 이 태그를 가리키는 낱말

    def __post_init__(self) -> None:
        _require_one_line(self.name, "세부 태그의 이름")
        _require_one_line(self.description, f"세부 태그 {self.name}의 설명")
        _require_words(self.words, f"세부 태그 {self.name}")
        if TAG_SEPARATOR in self.name:
            raise InvalidTags(f"태그 이름에는 {TAG_SEPARATOR!r}를 쓸 수 없습니다: {self.name!r}")


@dataclass(frozen=True, slots=True)
class UpperTag:
    name: str
    description: str
    words: tuple[str, ...]
    details: tuple[DetailTag, ...]   # 적힌 순서를 지킨다

    def __post_init__(self) -> None:
        _require_one_line(self.name, "상위 태그의 이름")
        _require_one_line(self.description, f"상위 태그 {self.name}의 설명")
        _require_words(self.words, f"상위 태그 {self.name}")
        if TAG_SEPARATOR in self.name:
            raise InvalidTags(f"태그 이름에는 {TAG_SEPARATOR!r}를 쓸 수 없습니다: {self.name!r}")
        if not self.details:
            raise InvalidTags(f"상위 태그 {self.name}에 세부 태그가 없습니다")

    @property
    def detail_names(self) -> tuple[str, ...]:
        return tuple(detail.name for detail in self.details)


def word_pattern(word: str) -> re.Pattern:
    """글에서 그 낱말을 찾는 틀. 영문·숫자로 된 낱말은 다른 영문·숫자에 붙어 있으면 찾지 않는다.

    "EV"가 "REVIEW" 안에서 찾아지는 일을 막으려는 것이다. 한글 낱말은 조사가 붙으므로 어디에 있든 찾는다.
    영문 대소문자는 가리지 않는다.
    """
    found = re.escape(word)
    if _ASCII_WORD.fullmatch(word):
        found = rf"(?<![A-Za-z0-9]){found}(?![A-Za-z0-9])"
    return re.compile(found, re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class TagSet:
    """태그 묶음: 상위 태그들과 그 아래 세부 태그들."""
    version: int
    uppers: tuple[UpperTag, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.version, int) or isinstance(self.version, bool) or self.version < 1:
            raise InvalidTags(f"version은 1 이상의 정수여야 합니다: {self.version!r}")
        if len(self.uppers) < _MIN_UPPERS:
            raise InvalidTags(f"상위 태그는 {_MIN_UPPERS}개 이상 있어야 합니다: {len(self.uppers)}개")
        names = [*self.upper_names, *(detail for upper in self.uppers for detail in upper.detail_names)]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise InvalidTags(f"이름이 같은 태그가 있습니다 (상위 태그와 세부 태그를 통틀어 겹치면 안 됩니다): {repeated}")

    @property
    def upper_names(self) -> tuple[str, ...]:
        return tuple(upper.name for upper in self.uppers)

    @property
    def all_tags(self) -> tuple[Tag, ...]:
        """세부 태그까지 적은 태그 전부. 설정에 적힌 순서."""
        return tuple(Tag(upper.name, detail) for upper in self.uppers for detail in upper.detail_names)

    @property
    def fingerprint(self) -> str:
        """태그 묶음의 지문. 태그의 이름, 설명, 순서 가운데 하나라도 바뀌면 달라진다. 낱말은 넣지 않는다.

        낱말은 모델에게 주는 지시문에 들어가지 않으므로, 낱말만 고쳐서는 붙여 둔 태그가 낡지 않는다.
        """
        lines = [f"{upper.name}\t{upper.description}" for upper in self.uppers]
        lines += [f"{upper.name}{TAG_SEPARATOR}{detail.name}\t{detail.description}"
                  for upper in self.uppers for detail in upper.details]
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]

    @property
    def words_fingerprint(self) -> str:
        """낱말의 지문. 어느 태그의 낱말이든 하나라도 바뀌면 달라진다.

        낱말로 태그를 정하는 방식은 낱말을 고치면 붙는 태그가 달라지므로, 붙여 둔 태그가 낡았는지를 이것으로 안다.
        """
        lines = [f"{upper.name}\t{WORD_SEPARATOR.join(upper.words)}" for upper in self.uppers]
        lines += [f"{upper.name}{TAG_SEPARATOR}{detail.name}\t{WORD_SEPARATOR.join(detail.words)}"
                  for upper in self.uppers for detail in upper.details]
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]

    def upper(self, name: str) -> UpperTag:
        for upper in self.uppers:
            if upper.name == name:
                return upper
        raise InvalidTags(f"없는 상위 태그입니다: {name!r} (있는 것: {list(self.upper_names)})")

    def definition_of(self, tag: Tag) -> "UpperTag | DetailTag":
        """그 태그의 이름과 설명이 적힌 것. 세부 태그까지 적은 태그면 세부 태그의 것이다."""
        upper = self.upper(tag.upper)
        if tag.detail == UPPER_ONLY:
            return upper
        for detail in upper.details:
            if detail.name == tag.detail:
                return detail
        raise InvalidTags(f"상위 태그 {tag.upper}에 없는 세부 태그입니다: {tag.detail!r}")

    def has(self, tag: Tag) -> bool:
        """이 묶음에 있는 태그인가. 상위 태그만 적은 태그도 있는 태그다."""
        if tag.upper not in self.upper_names:
            return False
        return tag.detail == UPPER_ONLY or tag.detail in self.upper(tag.upper).detail_names

    def parse(self, text: str) -> Tag:
        """글로 적은 태그("에너지/태양광", "에너지")를 읽는다. 묶음에 없는 태그면 오류."""
        upper, _, detail = text.partition(TAG_SEPARATOR)
        tag = Tag(upper, detail)
        if not self.has(tag):
            raise InvalidTags(f"태그 묶음에 없는 태그입니다: {text!r}")
        return tag

    def tags_named_in(self, text: str) -> frozenset[Tag]:
        """글에 든 낱말이 가리키는 태그들.

        세부 태그의 낱말이 있으면 그 세부 태그를, 상위 태그의 낱말만 있으면 상위 태그만 적은 태그를 돌려준다.
        낱말이 있다고 그 태그가 맞는 것은 아니다. 후보를 뽑거나 사람의 말을 알아들을 때만 쓴다.
        """
        named = set()
        for upper in self.uppers:
            details = {Tag(upper.name, detail.name) for detail in upper.details
                       if any(word_pattern(word).search(text) for word in detail.words)}
            if details:
                named |= details
            elif any(word_pattern(word).search(text) for word in upper.words):
                named.add(Tag(upper.name))
        return frozenset(named)


def uppers_of(tags: frozenset[Tag] | set[Tag]) -> frozenset[str]:
    """태그들이 속한 상위 태그의 이름들."""
    return frozenset(tag.upper for tag in tags)


def merged_tags(first: frozenset[Tag], second: frozenset[Tag]) -> frozenset[Tag]:
    """두 쪽이 붙인 태그를 합친다. 어느 한쪽이라도 붙인 태그는 모두 남긴다.

    같은 상위 태그의 세부 태그가 있으면 상위 태그만 적은 태그는 뺀다. 세부 태그가 이미 그 상위 태그를 말해 준다.
    """
    both = first | second
    uppers_with_detail = {tag.upper for tag in both if tag.detail != UPPER_ONLY}
    return frozenset(tag for tag in both if tag.detail != UPPER_ONLY or tag.upper not in uppers_with_detail)


def _detail(table: object, upper_name: str) -> DetailTag:
    if not isinstance(table, dict) or set(table) != _DETAIL_FIELDS:
        raise InvalidTags(f"상위 태그 {upper_name}의 세부 태그에는 {sorted(_DETAIL_FIELDS)}를 적습니다: {table!r}")
    return DetailTag(table["name"], table["description"], _require_words(table["words"], str(table["name"])))


def _upper(table: object, position: int) -> UpperTag:
    if not isinstance(table, dict) or set(table) != _UPPER_FIELDS:
        raise InvalidTags(f"{position}번째 상위 태그에는 {sorted(_UPPER_FIELDS)}를 적습니다: {table!r}")
    details = table["details"]
    if not isinstance(details, list):
        raise InvalidTags(f"{position}번째 상위 태그의 details는 목록이어야 합니다")
    name = _require_one_line(table["name"], f"{position}번째 상위 태그의 이름")
    return UpperTag(name, table["description"], _require_words(table["words"], name),
                    tuple(_detail(detail, name) for detail in details))


def load_tags(path: Path) -> TagSet:
    """태그 설정 파일을 읽는다."""
    try:
        with open(path, "rb") as handle:
            content = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidTags(f"태그 설정 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidTags(f"태그 설정 파일을 읽을 수 없습니다: {path} ({error})") from None
    if set(content) != {"version", "uppers"} or not isinstance(content["uppers"], list):
        raise InvalidTags(f"태그 설정 파일에는 version과 [[uppers]]만 있어야 합니다: {sorted(content)}")
    uppers = tuple(_upper(table, position) for position, table in enumerate(content["uppers"], start=1))
    return TagSet(content["version"], uppers)
