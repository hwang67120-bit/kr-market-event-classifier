"""제목을 글자 조각의 무게로 바꾼다 (docs/design.md 31번).

글자 조각: 제목에서 이어진 글자 한 개, 두 개, 세 개를 잘라 낸 것. "반도체"라면 "반", "도", "체", "반도", "도체", "반도체".
낱말로 자르지 않는 까닭: 한국어는 조사가 붙어 낱말의 꼴이 바뀌고, 낱말을 가르는 도구를 따로 받아야 한다.

무게(TF-IDF): 그 조각이 이 제목에 몇 번 나왔는지에, 드문 조각일수록 큰 값을 곱한 것.
어느 제목에나 나오는 조각(빈칸, "다")은 무게가 작고, 몇 제목에만 나오는 조각("반도체")은 무게가 크다.
제목마다 무게들의 길이를 1로 맞춘다. 긴 제목이라고 값이 커지지 않게 하려는 것이다.

계산 라이브러리를 쓰지 않는다. 그래서 어느 실행 환경에서도 시험할 수 있다.
"""
import math
from collections import Counter
from collections.abc import Sequence

NGRAM_SIZES = (1, 2, 3)   # 잘라 내는 글자 조각의 길이들
MIN_TITLES = 2            # 이 수보다 적은 제목에 나온 조각은 쓰지 않는다. 한 제목에만 나온 조각은 외울 거리만 된다


def ngrams_of(title: str) -> Counter[str]:
    """제목의 글자 조각과 그 횟수. 영문은 소문자로 바꾸고, 이어진 빈칸은 하나로 줄인다."""
    text = " ".join(title.lower().split())
    return Counter(text[start:start + size] for size in NGRAM_SIZES for start in range(len(text) - size + 1))


class NgramWeights:
    """학습 제목에서 고른 글자 조각들과, 조각마다의 드문 정도. fit_ngrams 로 만든다."""

    def __init__(self, ngrams: Sequence[str], rarity: Sequence[float]) -> None:
        if len(ngrams) != len(rarity) or not ngrams:
            raise ValueError(f"조각과 드문 정도의 수가 같고 하나 이상이어야 합니다: {len(ngrams)}, {len(rarity)}")
        self.ngrams, self.rarity = tuple(ngrams), tuple(rarity)
        self._position = {ngram: position for position, ngram in enumerate(self.ngrams)}

    def row(self, title: str) -> dict[int, float]:
        """제목 하나의 무게들: 조각의 자리 → 무게. 고른 조각이 하나도 없는 제목은 빈 것."""
        weights = {self._position[ngram]: count * self.rarity[self._position[ngram]]
                   for ngram, count in ngrams_of(title).items() if ngram in self._position}
        length = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {position: weight / length for position, weight in weights.items()}


def fit_ngrams(titles: Sequence[str], min_titles: int = MIN_TITLES) -> NgramWeights:
    """학습 제목들에서 쓸 조각을 고르고 드문 정도를 잰다. 재는 제목은 여기에 넣지 않는다."""
    titles_with = Counter(ngram for title in titles for ngram in ngrams_of(title))
    kept = sorted(ngram for ngram, count in titles_with.items() if count >= min_titles)
    if not kept:
        raise ValueError(f"제목 {min_titles}개 이상에 나온 글자 조각이 없습니다 (제목 {len(titles)}개)")
    # 드문 정도: ln((1 + 제목 수) / (1 + 그 조각이 나온 제목 수)) + 1. 모든 제목에 나온 조각이 1이다
    rarity = [math.log((1 + len(titles)) / (1 + titles_with[ngram])) + 1 for ngram in kept]
    return NgramWeights(kept, rarity)
