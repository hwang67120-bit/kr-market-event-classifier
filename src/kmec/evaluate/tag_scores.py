"""태그 점수: 붙인 태그를 정답과 견주어 센다 (docs/design.md 23번).

재는 것은 "찾아야 할 뉴스를 빠짐없이 찾으면서, 아닌 뉴스를 끌어오지 않는가"이다.
전체 가운데 몇 건이 맞았는지(정확도)는 재지 않는다. 태그가 붙지 않는 제목이 많아서,
아무 태그도 붙이지 않아도 정확도는 높게 나오기 때문이다.

- 맞음(hit): 꼭 붙어야 하는 태그를 붙였다.
- 놓침(missed): 꼭 붙어야 하는 태그를 붙이지 않았다. 찾아야 할 뉴스를 잘못 걸러낸 것이다.
- 틀림(wrong): 정답에 없는 태그를 붙였다. 붙어도 되는 태그는 세지 않는다.
- 정밀도: 붙인 것 가운데 맞은 비율. 재현율: 붙어야 하는 것 가운데 붙인 비율. F1: 둘의 조화 평균.

상위 태그와 세부 태그를 따로 센다.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kmec.domain.tag_answers import TagAnswer
from kmec.domain.tags import Tag, uppers_of


@dataclass(frozen=True, slots=True)
class Counts:
    hit: int = 0
    missed: int = 0
    wrong: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.hit + other.hit, self.missed + other.missed, self.wrong + other.wrong)

    @property
    def precision(self) -> float | None:
        """붙인 것 가운데 맞은 비율. 붙인 것이 없으면 None."""
        return self.hit / (self.hit + self.wrong) if self.hit + self.wrong else None

    @property
    def recall(self) -> float | None:
        """붙어야 하는 것 가운데 붙인 비율. 붙어야 하는 것이 없으면 None."""
        return self.hit / (self.hit + self.missed) if self.hit + self.missed else None

    @property
    def f1(self) -> float | None:
        precision, recall = self.precision, self.recall
        if precision is None or recall is None or precision + recall == 0:
            return None
        return 2 * precision * recall / (precision + recall)


def _counts(given: frozenset, required: frozenset, allowed: frozenset) -> Counts:
    return Counts(hit=len(given & required), missed=len(required - given), wrong=len(given - required - allowed))


def upper_counts(answer: TagAnswer, tags: frozenset[Tag]) -> Counts:
    """상위 태그로 센 것. 세부 태그가 달라도 상위 태그가 같으면 맞은 것이다."""
    return _counts(uppers_of(tags), answer.required_uppers, answer.allowed_uppers)


def detail_counts(answer: TagAnswer, tags: frozenset[Tag]) -> Counts:
    """세부 태그로 센 것. 상위 태그만 붙인 태그는 세지 않는다."""
    given = frozenset(tag for tag in tags if tag.detail)
    return _counts(given, answer.required_details, answer.allowed_details)


@dataclass(frozen=True, slots=True)
class TagScore:
    upper: Counts
    detail: Counts
    titles: int               # 잰 제목 수
    titles_to_find: int       # 꼭 붙어야 하는 상위 태그가 있는 제목 수
    titles_missed: int        # 그 가운데 상위 태그를 하나라도 놓친 제목 수 (잘못 걸러낸 뉴스)
    titles_wrong: int         # 정답에 없는 상위 태그가 하나라도 붙은 제목 수 (잘못 끌어온 뉴스)


def score_tags(answers: Sequence[TagAnswer], tags_by_doc: Mapping[str, frozenset[Tag]]) -> TagScore:
    """정답마다 붙인 태그를 견주어 센다. 붙인 태그가 없는 문서는 태그가 0개인 것으로 본다."""
    upper, detail, missed, wrong = Counts(), Counts(), 0, 0
    for answer in answers:
        tags = tags_by_doc.get(answer.doc_id, frozenset())
        of_title = upper_counts(answer, tags)
        upper, detail = upper + of_title, detail + detail_counts(answer, tags)
        missed += of_title.missed > 0
        wrong += of_title.wrong > 0
    return TagScore(upper, detail, titles=len(answers),
                    titles_to_find=sum(bool(answer.required_uppers) for answer in answers),
                    titles_missed=missed, titles_wrong=wrong)


def same_answer_share(first: Mapping[str, frozenset[Tag]], second: Mapping[str, frozenset[Tag]]) -> float:
    """같은 제목을 두 번 물었을 때 태그가 똑같이 붙은 제목의 비율."""
    doc_ids = first.keys() & second.keys()
    if not doc_ids:
        raise ValueError("두 번 모두 물은 제목이 없습니다")
    return sum(first[doc_id] == second[doc_id] for doc_id in doc_ids) / len(doc_ids)


def upper_counts_by_tag(answers: Sequence[TagAnswer],
                        tags_by_doc: Mapping[str, frozenset[Tag]]) -> dict[str, Counts]:
    """상위 태그마다 따로 센 것 (상위 태그의 이름 → 센 것). 맞음도 놓침도 틀림도 없는 태그는 들어 있지 않다."""
    by_tag: dict[str, Counts] = {}
    for answer in answers:
        given = uppers_of(tags_by_doc.get(answer.doc_id, frozenset()))
        seen = [(name, Counts(hit=1) if name in given else Counts(missed=1)) for name in answer.required_uppers]
        seen += [(name, Counts(wrong=1)) for name in given - answer.required_uppers - answer.allowed_uppers]
        for name, counts in seen:
            by_tag[name] = by_tag.get(name, Counts()) + counts
    return by_tag


@dataclass(frozen=True, slots=True)
class PairedHits:
    """꼭 붙어야 하는 상위 태그 하나하나를, 두 방식이 붙였는지 짝지어 센 것."""
    both: int = 0
    only_first: int = 0
    only_second: int = 0
    neither: int = 0


def paired_upper_hits(answers: Sequence[TagAnswer], first: Mapping[str, frozenset[Tag]],
                      second: Mapping[str, frozenset[Tag]]) -> PairedHits:
    """꼭 붙어야 하는 상위 태그마다, 첫째 방식과 둘째 방식이 그것을 붙였는지 짝지어 센다."""
    seen = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
    for answer in answers:
        by_first = uppers_of(first.get(answer.doc_id, frozenset()))
        by_second = uppers_of(second.get(answer.doc_id, frozenset()))
        for name in answer.required_uppers:
            seen[name in by_first, name in by_second] += 1
    return PairedHits(seen[True, True], seen[True, False], seen[False, True], seen[False, False])
