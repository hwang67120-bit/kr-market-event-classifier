"""미세 조정에 쓰는 글의 모양: 작은 모델에게 제목을 주고 상위 태그를 적게 하는 물음과 답 (docs/design.md 29번).

미세 조정: 이미 만들어진 모델을 내 자료로 조금 더 학습시키는 것.
학습할 때와 물을 때 같은 글을 쓰도록 한곳에 둔다. 학습은 kmec.train.tag_tuner 가 한다.

- 지시문: 상위 태그의 이름과 설명을 한 줄씩 적고, 답의 모양을 적는다.
- 물음: 제목 한 줄.
- 답: 상위 태그의 이름을 태그 묶음에 적힌 순서대로 쉼표로 잇는다. 붙일 태그가 없으면 "없음".
- 답을 읽을 때 태그 묶음에 없는 이름은 버린다 (모델이 지어낸 태그).

세부 태그는 다루지 않는다. 정답에 한두 개뿐인 세부 태그가 많아 학습할 만큼이 못 된다.
"""
import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from kmec.domain.tags import Tag, TagSet

NO_TAG = "없음"            # 붙일 태그가 없을 때 적는 답
NAME_SEPARATOR = ","       # 답에서 태그 이름 사이에 두는 글자


@dataclass(frozen=True, slots=True)
class TuningExample:
    """제목 하나와, 그 제목에 꼭 붙어야 하는 상위 태그들."""
    doc_id: str
    title: str
    uppers: frozenset[str]


def instruction_for(tag_set: TagSet) -> str:
    """모델에게 주는 지시문. 학습할 때와 물을 때 똑같이 쓴다."""
    lines = ["뉴스 제목이 다루는 산업을 아래 태그에서 고릅니다.", ""]
    lines += [f"- {upper.name}: {upper.description}" for upper in tag_set.uppers]
    lines += ["", f"제목이 그 산업의 일을 다룰 때만 고릅니다. 맞는 태그의 이름만 쉼표로 이어 적습니다. "
                  f"맞는 태그가 없으면 {NO_TAG}이라고 적습니다."]
    return "\n".join(lines)


def question_for(title: str) -> str:
    return f"제목: {title}"


def answer_for(uppers: Iterable[str], tag_set: TagSet) -> str:
    """그 상위 태그들을 답의 모양으로 적는다. 태그 묶음에 적힌 순서를 따르므로 같은 태그들은 늘 같은 글이 된다."""
    wanted = set(uppers)
    unknown = wanted - set(tag_set.upper_names)
    if unknown:
        raise ValueError(f"태그 묶음에 없는 상위 태그입니다: {sorted(unknown)}")
    names = [name for name in tag_set.upper_names if name in wanted]
    return f"{NAME_SEPARATOR} ".join(names) if names else NO_TAG


@dataclass(frozen=True, slots=True)
class ReadAnswer:
    """모델의 답에서 읽은 것."""
    tags: frozenset[Tag]              # 태그 묶음에 있는 상위 태그 (세부 태그 없이)
    not_tags: tuple[str, ...]         # 태그 묶음에 없어 버린 말 (모델이 지어낸 태그, 빈 답 등)

    @property
    def is_clean(self) -> bool:
        """버린 말 없이 모두 읽었는가."""
        return not self.not_tags


def read_answer(text: str, tag_set: TagSet) -> ReadAnswer:
    """모델의 답을 읽는다. 태그 묶음에 없는 이름은 태그로 치지 않고 따로 적는다."""
    names = [name.strip() for name in text.strip().split(NAME_SEPARATOR)]
    if names == [NO_TAG]:
        return ReadAnswer(frozenset(), ())
    known = set(tag_set.upper_names)
    return ReadAnswer(frozenset(Tag(name) for name in names if name in known),
                      tuple(name for name in names if name not in known))


def split_examples(examples: Sequence[TuningExample],
                   held_out_count: int) -> tuple[list[TuningExample], list[TuningExample]]:
    """학습에 쓸 것과 떼어 둘 것으로 나눈다. (학습에 쓸 것, 떼어 둔 것)을 돌려준다.

    떼어 둔 것은 학습에 쓰지 않고, 얼마나 학습할지를 고를 때 잰다.
    문서 번호의 지문 순서로 나누므로, 같은 자료는 언제 어디서 나눠도 똑같이 나뉜다.
    """
    if not 0 < held_out_count < len(examples):
        raise ValueError(f"떼어 둘 수는 1 이상이고 전체({len(examples)}개)보다 작아야 합니다: {held_out_count}")
    shuffled = sorted(examples, key=lambda example: hashlib.sha256(example.doc_id.encode("utf-8")).hexdigest())
    return shuffled[held_out_count:], shuffled[:held_out_count]
