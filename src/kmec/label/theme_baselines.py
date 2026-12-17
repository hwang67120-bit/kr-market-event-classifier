"""테마 가르기의 견줄 방식 셋 (docs/design.md 18번의 "쓰지 않기로 한 방식").

LLM에 묻지 않고 테마를 가르는 방식이다. 칸 고르기와 견주려고 두었고, 서비스에서는 쓰지 않는다.
- 벡터 유사성만: 제목과 찾는 테마의 유사성이 기준값보다 높으면 남긴다.
- 형제 테마끼리 견주기: 찾는 테마와의 유사성이 다른 형제 테마 모두보다 높으면 남긴다.
- 낱말 규칙: 제목에 테마 낱말이 있으면 남긴다.

벡터: 글을 숫자 줄로 바꾼 것. 벡터 유사성: 두 벡터가 가리키는 방향이 얼마나 같은지 재는 값
(코사인 유사성). 1에 가까울수록 두 글이 가깝다.
"""
import math
from collections.abc import Sequence
from typing import Protocol

from kmec.domain.themes import ThemeBucket

Vector = Sequence[float]


class Embedder(Protocol):
    """글을 벡터로 바꾸는 것. 실제로는 OllamaEmbedder이고, 시험에서는 가짜로 바꾼다."""
    model: str

    def vectors(self, texts: Sequence[str]) -> list[list[float]]: ...


def bucket_text(bucket: ThemeBucket) -> str:
    """칸을 벡터로 바꿀 때 쓰는 글: 이름과 테마 설명."""
    return f"{bucket.name}: {bucket.description}"


def similarity(first: Vector, second: Vector) -> float:
    """두 벡터의 유사성."""
    if len(first) != len(second):
        raise ValueError(f"두 벡터의 길이가 다릅니다: {len(first)}, {len(second)}")
    lengths = math.sqrt(sum(x * x for x in first)) * math.sqrt(sum(y * y for y in second))
    if lengths == 0:
        raise ValueError("길이가 0인 벡터와는 유사성을 잴 수 없습니다")
    return sum(x * y for x, y in zip(first, second)) / lengths


def lead_over_siblings(title: Vector, target: Vector, siblings: Sequence[Vector]) -> float:
    """찾는 테마와의 유사성이 형제 테마 가운데 가장 가까운 것을 얼마나 앞서는가. 0보다 커야 찾는 테마가 1등이다."""
    return similarity(title, target) - max(similarity(title, sibling) for sibling in siblings)


def has_theme_word(title: str, theme_words: Sequence[str]) -> bool:
    return any(word in title for word in theme_words)


def count_right(real_scores: Sequence[float], fake_scores: Sequence[float], threshold: float) -> int:
    """점수가 기준값보다 높은 것을 남길 때 맞는 수: 남은 진짜와 걸러진 가짜."""
    return sum(score > threshold for score in real_scores) + sum(score <= threshold for score in fake_scores)


def best_threshold(real_scores: Sequence[float], fake_scores: Sequence[float]) -> float:
    """이 점수들에서 가장 많이 맞는 기준값.

    답을 보고 고르는 값이라, 이 기준값으로 낸 맞은 수는 그 방식이 낼 수 있는 가장 좋은 수다.
    """
    scores = sorted({*real_scores, *fake_scores})
    if len(scores) < 2:
        raise ValueError("기준값을 고르려면 서로 다른 점수가 둘 이상 있어야 합니다")
    between = [(low + high) / 2 for low, high in zip(scores, scores[1:])]
    return max(between, key=lambda threshold: count_right(real_scores, fake_scores, threshold))
