"""쉬운 설명 사전: 범주마다, 주식을 모르는 사람이 읽을 설명과 예시, 그 설명을 어디서 확인했는지 (docs/design.md 26번).

configs/explanations.toml 한 곳에서만 읽는다.

- 설명은 미리 써 둔 고정된 글이다. 기사마다 LLM이 새로 쓰지 않는다.
- 예시는 그 범주에 드는 제목을 지어낸 것이다. 실제 공시나 기사의 제목이 아니다.
- 범주 목록(categories.toml)의 description은 LLM에 주는 프롬프트에 들어간다. 그 글을 고치면 라벨이 달라질 수 있어서,
  화면에 보일 글은 여기에 따로 둔다.
- 설명마다 출처를 어디까지 확인했는지(source_check)를 적는다. 확인하지 못한 것을 확인한 것처럼 보이지 않게 하려는 것이다.
- 투자 조언으로 읽힐 낱말(ADVICE_WORDS)이 든 설명과 예시는 읽지 않고 오류를 낸다.
"""
import tomllib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from kmec.domain.categories import CategorySet

MAX_EASY_CHARS = 120    # 쉬운 설명의 최대 길이. 한두 문장이 들어가는 길이다
MAX_EXAMPLE_CHARS = 50  # 예시 제목의 최대 길이. 실제 제목 하나만큼이다

# 출처를 어디까지 확인했나
FULL = "full"                # 설명의 내용을 모두 공식 출처에서 읽었다
PARTIAL = "partial"          # 일부만 공식 출처에서 읽었다. 무엇이 빠졌는지는 source_note에 적는다
NOT_CHECKED = "none"         # 공식 출처에서 확인하지 못했다
NOT_NEEDED = "not_needed"    # 이 프로젝트가 정한 범주라 공식 정의가 없다
SOURCE_CHECKS = (FULL, PARTIAL, NOT_CHECKED, NOT_NEEDED)
SOURCE_CHECK_NAMES = {       # 사람에게 보여 줄 말
    FULL: "설명의 내용을 모두 공식 출처에서 읽음",
    PARTIAL: "일부만 공식 출처에서 읽음",
    NOT_CHECKED: "공식 출처에서 확인하지 못함",
    NOT_NEEDED: "이 프로젝트가 정한 범주라 공식 정의가 없음",
}

# 설명에 쓰지 않는 낱말. 설명은 뜻만 풀고, 사라거나 팔라거나 값이 어떻게 된다는 말은 하지 않는다.
# "주가"는 넣지 않았다. "주요주주가"처럼 다른 말 안에 들어 있어서 멀쩡한 설명이 막힌다.
ADVICE_WORDS = ("호재", "악재", "매수", "매도", "추천", "유망", "수익률", "사야", "팔아야", "오를", "내릴", "상승", "하락")

_SECURE_ADDRESS = "https://"


class InvalidExplanations(ValueError):
    """쉬운 설명 사전이 맞지 않는다."""


def _require_text(value: object, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise InvalidExplanations(f"{what}이(가) 비어 있습니다")


@dataclass(frozen=True, slots=True)
class Source:
    """설명을 확인한 공식 출처 하나."""
    name: str
    url: str

    def __post_init__(self) -> None:
        _require_text(self.name, "출처 이름")
        if not isinstance(self.url, str) or not self.url.startswith(_SECURE_ADDRESS):
            raise InvalidExplanations(f"출처 주소는 {_SECURE_ADDRESS} 로 시작해야 합니다: {self.url!r}")


@dataclass(frozen=True, slots=True)
class Explanation:
    """범주 하나의 쉬운 설명."""
    category: str
    easy: str                         # 주식을 모르는 사람이 읽을 설명. 한두 문장
    example: str                      # 이 범주에 드는 제목의 예. 지어낸 것이다
    source_check: str                 # 출처를 어디까지 확인했나. SOURCE_CHECKS 가운데 하나
    source_note: str = ""             # 무엇을 확인했고 무엇을 확인하지 못했나
    sources: tuple[Source, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.category, "범주 키")
        self._require_one_short_line("쉬운 설명", self.easy, MAX_EASY_CHARS)
        self._require_one_short_line("예시", self.example, MAX_EXAMPLE_CHARS)
        self._require_no_advice()
        self._require_sources_fit_the_check()

    def _require_one_short_line(self, what: str, text: str, max_chars: int) -> None:
        _require_text(text, f"{what} ({self.category})")
        if "\n" in text or len(text) > max_chars:
            raise InvalidExplanations(
                f"{what}은(는) 한 줄이고 {max_chars}자를 넘지 않아야 합니다 ({self.category}, {len(text)}자)"
            )

    def _require_no_advice(self) -> None:
        found = [word for word in ADVICE_WORDS if word in self.easy or word in self.example]
        if found:
            raise InvalidExplanations(
                f"쉬운 설명이나 예시에 투자 조언으로 읽힐 낱말이 있습니다 ({self.category}): {found}"
            )

    def _require_sources_fit_the_check(self) -> None:
        if self.source_check not in SOURCE_CHECKS:
            raise InvalidExplanations(
                f"source_check는 {SOURCE_CHECKS} 가운데 하나여야 합니다 ({self.category}): {self.source_check!r}"
            )
        read_a_source = self.source_check in (FULL, PARTIAL)
        if read_a_source and not self.sources:
            raise InvalidExplanations(f"출처를 확인했다고 적었는데 출처가 없습니다 ({self.category})")
        if not read_a_source and self.sources:
            raise InvalidExplanations(f"출처를 확인하지 않았다고 적었는데 출처가 있습니다 ({self.category})")
        if self.source_check != FULL:
            _require_text(self.source_note, f"source_note ({self.category}: 다 확인한 것이 아니면 까닭을 적습니다)")


@dataclass(frozen=True, slots=True)
class ExplanationSet:
    version: int
    category_version: int       # 이 설명이 맞춰 쓴 범주 목록의 판
    sources_read_on: date       # 출처를 읽은 날. 출처의 글은 나중에 바뀔 수 있다
    explanations: tuple[Explanation, ...]

    def of(self, category: str) -> Explanation:
        """그 범주의 설명. 사전에 없는 범주면 오류."""
        for explanation in self.explanations:
            if explanation.category == category:
                return explanation
        raise InvalidExplanations(f"쉬운 설명 사전에 없는 범주입니다: {category!r}")


def _positive_int(raw: dict, name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise InvalidExplanations(f"{name}은 1 이상의 정수여야 합니다: {value!r}")
    return value


def _read_sources(entry: dict) -> tuple[Source, ...]:
    listed = entry.get("sources", [])
    if not isinstance(listed, list):
        raise InvalidExplanations(f"sources는 [[explanation.sources]] 꼴로 적습니다 ({entry.get('category')})")
    sources = []
    for source in listed:
        if not isinstance(source, dict) or set(source) != {"name", "url"}:
            raise InvalidExplanations(f"출처에는 name과 url만 적습니다: {source!r}")
        sources.append(Source(source["name"], source["url"]))
    return tuple(sources)


def _read_explanation(entry: object) -> Explanation:
    needed = {"category", "easy", "example", "source_check"}
    allowed = needed | {"source_note", "sources"}
    if not isinstance(entry, dict) or not needed <= set(entry) <= allowed:
        raise InvalidExplanations(f"설명에는 {sorted(allowed)} 만 적고 {sorted(needed)} 는 꼭 적습니다: {entry!r}")
    return Explanation(entry["category"], entry["easy"], entry["example"], entry["source_check"],
                       entry.get("source_note", ""), _read_sources(entry))


def _require_one_per_category(explanations: list[Explanation], categories: CategorySet) -> None:
    explained = [explanation.category for explanation in explanations]
    repeated = sorted({key for key in explained if explained.count(key) > 1})
    missing = sorted(set(categories.keys) - set(explained))
    unknown = sorted(set(explained) - set(categories.keys))
    if repeated or missing or unknown:
        raise InvalidExplanations(
            f"범주마다 설명이 꼭 하나 있어야 합니다 (두 번 나옴: {repeated}, 빠짐: {missing}, 범주 목록에 없음: {unknown})"
        )


def load_explanations(path: Path, categories: CategorySet) -> ExplanationSet:
    """쉬운 설명 사전을 읽는다. 범주 목록과 판 번호가 다르거나 범주마다 설명이 하나씩 있지 않으면 오류."""
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    unknown = set(raw) - {"version", "category_version", "sources_read_on", "explanation"}
    if unknown:
        raise InvalidExplanations(f"모르는 항목이 있습니다: {sorted(unknown)}")
    version = _positive_int(raw, "version")
    category_version = _positive_int(raw, "category_version")
    if category_version != categories.version:
        raise InvalidExplanations(
            f"이 설명은 범주 {category_version}판에 맞춰 쓴 것인데 지금 범주는 {categories.version}판입니다. "
            "설명을 새 범주에 맞게 고친 뒤 version과 category_version을 올리세요."
        )
    read_on = raw.get("sources_read_on")
    if not isinstance(read_on, date) or isinstance(read_on, datetime):
        raise InvalidExplanations(f"sources_read_on은 날짜여야 합니다 (예: 2026-12-23): {read_on!r}")
    entries = raw.get("explanation")
    if not isinstance(entries, list) or not entries:
        raise InvalidExplanations("설명은 [[explanation]] 꼴로 하나 이상 적습니다")
    explanations = [_read_explanation(entry) for entry in entries]
    _require_one_per_category(explanations, categories)
    return ExplanationSet(version, category_version, read_on, tuple(explanations))
