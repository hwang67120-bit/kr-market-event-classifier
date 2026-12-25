"""쉬운 설명 사전에서 찾기: 물은 말이 어느 범주의 설명에 드는가 (docs/design.md 27번의 조각 가-4).

사전(kmec.domain.explanations)에는 범주마다 설명이 하나씩 있다. 낱말 하나하나의 설명은 없다 (15번의 33).
그래서 이렇게 찾는다.

- 범주 키나 범주 이름을 그대로 적었으면 그 범주다.
- 아니면 낱말로 본다. 그 낱말이 범주의 이름이나 쉬운 설명 글 안에 나오는 범주를 모두 찾는다.
  공백은 떼고 견준다. "정기 보고서"와 "정기보고서"를 같게 보기 위해서다.
- 범주가 꼭 하나일 때만 설명을 준다. 하나도 없으면 사전에 없는 말이고, 여럿이면 어느 범주를 묻는지 가릴 수 없다.
  어느 쪽이든 설명을 대신 골라 주지 않는다.
- 예시 제목에서는 찾지 않는다. 지어낸 제목이라, 거기에만 나오는 낱말은 설명이 풀어 주지 않는다.
- 프롬프트에 들어가는 글(categories.toml의 description)에서도 찾지 않는다. 사람에게 보이는 글이 아니다.
"""
from dataclasses import dataclass

from kmec.domain.categories import Category, CategorySet, NotACategory, category_key_of
from kmec.domain.explanations import Explanation, ExplanationSet

MIN_WORD_CHARS = 2    # 한 글자는 거의 모든 설명에 나와서 받지 않는다
MAX_WORD_CHARS = 30   # 이보다 긴 글은 낱말이나 범주 이름으로 보지 않는다


class InvalidWord(ValueError):
    """사전에서 찾을 말이 아니다 (너무 짧거나 너무 길다)."""


def _without_spaces(text: str) -> str:
    return "".join(text.split())


def checked_word(written: str) -> str:
    """적어 넣은 글을 한 줄의 말로. 너무 짧거나 길면 InvalidWord."""
    word = " ".join(written.split())
    if len(word) < MIN_WORD_CHARS:
        raise InvalidWord(f"찾을 말이 너무 짧습니다: {word!r}. {MIN_WORD_CHARS}자부터 받습니다")
    if len(word) > MAX_WORD_CHARS:
        raise InvalidWord(f"찾을 말이 너무 깁니다 ({len(word)}자). {MAX_WORD_CHARS}자까지 받습니다")
    return word


@dataclass(frozen=True, slots=True)
class WordLookup:
    """물은 말 하나를 사전에서 찾은 결과."""
    word: str                          # 물은 말 (한 줄로 고친 것)
    names_a_category: bool             # 범주 키나 범주 이름을 그대로 적었는가
    categories: tuple[Category, ...]   # 그 말이 든 범주. 범주 목록의 차례. 사전에 없는 말이면 ()
    explanation: Explanation | None    # 범주가 꼭 하나일 때 그 범주의 설명. 없거나 여럿이면 None

    @property
    def category(self) -> Category | None:
        """설명을 보여 줄 범주. 범주가 꼭 하나일 때만 있다."""
        return self.categories[0] if self.explanation is not None else None


def _named_category(word: str, categories: CategorySet) -> Category | None:
    try:
        return categories.get(category_key_of(word, categories))
    except NotACategory:
        return None


def _holds(word: str, category: Category, explanation: Explanation) -> bool:
    """그 낱말이 범주의 이름이나 쉬운 설명 글 안에 나오는가."""
    squeezed = _without_spaces(word)
    return squeezed in _without_spaces(category.name) or squeezed in _without_spaces(explanation.easy)


def look_up_word(written: str, explanations: ExplanationSet, categories: CategorySet) -> WordLookup:
    """물은 말이 든 범주를 찾는다. 범주가 꼭 하나일 때만 그 설명을 함께 돌려준다."""
    word = checked_word(written)
    named = _named_category(word, categories)
    if named is not None:
        return WordLookup(word, True, (named,), explanations.of(named.key))
    holding = tuple(category for category in categories.categories
                    if _holds(word, category, explanations.of(category.key)))
    explanation = explanations.of(holding[0].key) if len(holding) == 1 else None
    return WordLookup(word, False, holding, explanation)
