"""작은 분류 모델을 학습할 때 쓰는 자료의 모양과, 자료를 나누는 법 (docs/design.md 31번).

분류 모델: 제목을 넣으면 상위 태그마다 "이 태그가 맞을 것 같은 정도"를 0에서 1 사이의 점수로 내는 모델.
학습은 kmec.train.tag_classifier 가 한다. 여기에는 계산 라이브러리 없이 할 수 있는 것만 둔다.

- 날짜로 나누기: 학습 자료를 뉴스가 나온 날짜별로 묶고, 하루치씩 번갈아 떼어 두고 나머지 날들로 학습해 떼어 둔
  하루치를 잰다(교차 검증). 모든 제목이 한 번씩 "학습에 쓰이지 않은 제목"으로 재어진다.
  제목을 무작위로 나누지 않는 까닭: 같은 날에는 같은 일을 다룬 비슷한 제목이 여러 개 있다. 그것들이 학습하는 쪽과
  재는 쪽에 갈라져 들어가면, 본 것과 거의 같은 제목을 맞히게 되어 점수가 실제보다 높게 나온다.
- 기준값: 점수가 이 값 이상인 태그만 붙인다.
- 자동 라벨: 사람이 매긴 정답이 아니라, 다른 방식(LLM에 묻는 태그 방식)이 붙여 둔 태그. 틀린 것이 섞여 있다.
  자동 라벨로 학습할 때는 재는 데 쓸 제목과 글이 같은 제목을 학습에서 뺀다 (docs/design.md 33번).

세부 태그는 다루지 않는다 (kmec.domain.tag_tuning 과 같은 까닭).
"""
import hashlib
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from kmec.domain.tags import Tag


@dataclass(frozen=True, slots=True)
class LabeledTitle:
    """제목 하나와 그 정답."""
    doc_id: str
    title: str
    day: date                 # 뉴스가 나온 날짜
    wanted: frozenset[str]    # 꼭 붙어야 하는 상위 태그
    either: frozenset[str]    # 붙어도 되고 안 붙어도 되는 상위 태그. 학습할 때 이 태그는 맞고 틀림을 따지지 않는다

    def __post_init__(self) -> None:
        if self.wanted & self.either:
            raise ValueError(f"{self.doc_id}: 같은 태그가 wanted와 either에 함께 있습니다")


def split_by_day(titles: Sequence[LabeledTitle]) -> list[list[LabeledTitle]]:
    """제목을 날짜별 묶음으로 나눈다. 날짜가 이른 묶음부터 돌려준다. 날짜가 이틀 이상이어야 한다."""
    days = sorted({item.day for item in titles})
    if len(days) < 2:
        raise ValueError(f"하루치를 떼어 두고 나머지로 학습하려면 날짜가 이틀 이상이어야 합니다: {len(days)}일")
    return [[item for item in titles if item.day == day] for day in days]


def in_fixed_order(titles: Sequence[LabeledTitle]) -> list[LabeledTitle]:
    """제목을 문서 번호의 지문 순서로 늘어놓는다. 뒤섞인 것처럼 보이지만 같은 자료는 언제나 같은 순서가 된다.

    앞에서 몇 개만 잘라 쓰면 "무작위로 고른 일부"가 되고, 다시 해도 같은 일부가 골라진다.
    """
    return sorted(titles, key=lambda item: hashlib.sha256(item.doc_id.encode("utf-8")).hexdigest())


def title_key(title: str) -> str:
    """두 제목의 글이 같은지 견줄 때 쓰는 글. 앞뒤의 빈칸을 떼고 겹친 빈칸을 하나로 줄인다."""
    return " ".join(title.split())


def one_per_title(titles: Iterable[LabeledTitle]) -> list[LabeledTitle]:
    """글이 같은 제목은 앞의 것 하나만 남긴다. 같은 기사가 여러 문서로 들어와 있어도 한 번만 배운다."""
    kept: dict[str, LabeledTitle] = {}
    for item in titles:
        kept.setdefault(title_key(item.title), item)
    return list(kept.values())


def without_titles(titles: Iterable[LabeledTitle], unwanted_keys: Collection[str]) -> list[LabeledTitle]:
    """글이 unwanted_keys(title_key 로 바꾼 글들)에 든 제목을 뺀다."""
    return [item for item in titles if title_key(item.title) not in unwanted_keys]


def tags_over(scores: Mapping[str, float], threshold: float) -> frozenset[Tag]:
    """점수가 기준값 이상인 상위 태그들 (세부 태그 없이)."""
    return frozenset(Tag(name) for name, score in scores.items() if score >= threshold)
