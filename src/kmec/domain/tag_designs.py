"""태그를 붙이는 설계: 분류 모델의 점수를 다른 것과 합쳐, 제목 하나의 상위 태그를 정하는 법 (docs/design.md 34번).

분류 모델 하나만으로는 선을 넘지 못했다(33번). 여기서는 이미 있는 것들을 합치는 법을 적는다.
무엇이 나은지 견주는 일은 kmec.pipelines.choose_tag_design 이 한다.

- 글자 조각 모델만, 문장 벡터 모델만: 점수가 기준값 이상인 태그를 붙인다.
- 점수 평균: 두 모델이 낸 점수를 반씩 더한 값이 기준값 이상인 태그를 붙인다.
- 낱말 규칙을 더함: 글자 조각 모델이 붙인 태그에, 낱말 규칙(제목에 그 낱말이 있으면 붙임)이 붙인 태그를 더한다.
- 애매한 제목을 맡김: 글자 조각 모델의 점수가 애매한 구간(unsure_from 이상, 기준값 미만)에 든 태그가 하나라도 있는
  제목은, LLM에 묻는 방식이 낸 답을 그대로 쓴다. 나머지 제목은 글자 조각 모델이 정한다.
  LLM에 묻는 것은 느리므로(제목 하나에 0.6초쯤), 맡기는 제목이 적을수록 빠르다.

세부 태그는 다루지 않는다 (kmec.domain.tag_classifying 과 같은 까닭).
"""
from collections.abc import Mapping
from dataclasses import dataclass

from kmec.domain.tag_classifying import tags_over
from kmec.domain.tags import Tag, uppers_of

NGRAM, VECTOR, MEAN, NGRAM_WORDS, NGRAM_LLM = "ngram", "vector", "mean", "ngram+words", "ngram+llm"
DESIGN_KINDS = (NGRAM, VECTOR, MEAN, NGRAM_WORDS, NGRAM_LLM)


def upper_only(tags: frozenset[Tag] | set[Tag]) -> frozenset[Tag]:
    """세부 태그를 떼고 상위 태그만 남긴 태그들."""
    return frozenset(Tag(name) for name in uppers_of(tags))


def mean_scores(first: Mapping[str, float], second: Mapping[str, float]) -> dict[str, float]:
    """두 모델이 낸 점수를 태그마다 반씩 더한 것. 두 쪽의 태그 이름이 같아야 한다."""
    if first.keys() != second.keys():
        raise ValueError(f"두 점수의 태그 이름이 다릅니다: {sorted(first.keys() ^ second.keys())}")
    return {name: (first[name] + second[name]) / 2 for name in first}


@dataclass(frozen=True, slots=True)
class TitleSignals:
    """제목 하나의 태그를 정할 때 볼 수 있는 것들. 태그는 모두 상위 태그만 적은 것이다."""
    ngram_scores: Mapping[str, float]     # 글자 조각 모델이 낸 점수 (상위 태그 → 점수)
    vector_scores: Mapping[str, float]    # 문장 벡터 모델이 낸 점수
    word_tags: frozenset[Tag]             # 낱말 규칙이 붙인 태그
    llm_tags: frozenset[Tag]              # LLM에 묻는 방식이 붙인 태그


@dataclass(frozen=True, slots=True)
class TagDesign:
    """설계 하나와 그 값."""
    kind: str
    threshold: float                   # 기준값: 점수가 이 값 이상인 태그를 붙인다
    unsure_from: float | None = None   # 애매한 구간이 시작하는 점수. 애매한 제목을 맡기는 설계에만 있다

    def __post_init__(self) -> None:
        if self.kind not in DESIGN_KINDS:
            raise ValueError(f"모르는 설계입니다: {self.kind!r}")
        if self.kind != NGRAM_LLM and self.unsure_from is not None:
            raise ValueError(f"{self.kind} 설계에는 애매한 구간이 없습니다")
        if self.kind == NGRAM_LLM and (self.unsure_from is None or self.unsure_from >= self.threshold):
            raise ValueError(f"애매한 구간은 기준값({self.threshold:g})보다 낮은 점수에서 시작해야 합니다: "
                             f"{self.unsure_from!r}")

    def hands_over(self, signals: TitleSignals) -> bool:
        """이 제목을 LLM에 묻는 방식에 맡기는가."""
        if self.kind != NGRAM_LLM:
            return False
        return any(self.unsure_from <= score < self.threshold for score in signals.ngram_scores.values())

    def tags(self, signals: TitleSignals) -> frozenset[Tag]:
        """이 설계가 그 제목에 붙이는 상위 태그들."""
        if self.hands_over(signals):
            return signals.llm_tags
        tags = tags_over(self._scores(signals), self.threshold)
        return tags | signals.word_tags if self.kind == NGRAM_WORDS else tags

    def _scores(self, signals: TitleSignals) -> Mapping[str, float]:
        if self.kind == VECTOR:
            return signals.vector_scores
        if self.kind == MEAN:
            return mean_scores(signals.ngram_scores, signals.vector_scores)
        return signals.ngram_scores
