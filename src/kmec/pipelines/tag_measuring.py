"""태그를 재는 명령들이 함께 쓰는 것: 정답과 그 제목 읽기, 선(합격선), 센 것을 글과 기록으로 적기.

- 태그 정답은 벌마다 쓰임이 정해져 있다: 학습에 쓰는 벌, 재는 데만 쓰는 벌, 설계를 고르는 데 쓰는 벌,
  고른 설계를 한 번 재는 벌.
- 선: 상위 태그의 재현율과 정밀도가 이 값 이상이어야 그 방식을 쓴다 (docs/design.md 23번).

명령 둘(compare_tag_methods, tune_tags)에 들어 있던 것을 여러 명령이 가져다 써서 따로 두었다 (docs/design.md 32번).
"""
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.document import Document
from kmec.domain.settings import Settings
from kmec.domain.tag_answers import InvalidTagAnswers, TagAnswer, load_tag_answers
from kmec.domain.tags import TagSet, load_tags
from kmec.evaluate.tag_scores import Counts
from kmec.store.db import connect, get_document

TRAINING_ANSWERS, MEASURING_ANSWERS = (1, 2), (3,)   # 학습에 쓰는 태그 정답의 번호들, 재는 데만 쓰는 태그 정답의 번호
# 설계를 고르는 데 쓰는 태그 정답의 번호들 (docs/design.md 34번). 이미 한 번씩 재는 데 쓴 정답이라, 이것으로 센 숫자는
# 성과로 적지 않는다. 3벌은 그전의 명령들(tune_tags 등)이 재던 정답이라 위의 MEASURING_ANSWERS 에도 남아 있다.
CHOOSING_ANSWERS = (3, 4)
# 고른 설계를 한 번 재는 데만 쓰는 태그 정답의 번호 (docs/design.md 35번). 이것으로 값을 다시 고르지 않는다.
FINAL_ANSWERS = (5,)
RECALL_LINE, PRECISION_LINE = 0.90, 0.80        # 선: 상위 태그의 재현율과 정밀도 (docs/design.md 23번과 같음)


class TitlesNotStored(RuntimeError):
    """정답의 문서가 이 컴퓨터의 DB에 없다."""


@dataclass(frozen=True, slots=True)
class TitledAnswer:
    """정답 하나와, DB에서 찾은 그 문서."""
    answer: TagAnswer
    document: Document


def titled_answers(db_file: Path, answers: Sequence[TagAnswer]) -> list[TitledAnswer]:
    """정답의 문서를 DB에서 찾는다. DB에 없는 문서의 정답은 뺀다."""
    if not db_file.is_file():
        raise TitlesNotStored(f"DB가 없습니다: {db_file}")
    conn = connect(db_file)
    try:
        found = [(answer, get_document(conn, answer.doc_id)) for answer in answers]
    finally:
        conn.close()
    titled = [TitledAnswer(answer, document) for answer, document in found if document is not None]
    if not titled:
        raise TitlesNotStored("이 컴퓨터의 DB에는 정답의 문서가 하나도 없습니다 (제목을 받은 컴퓨터에서 실행합니다)")
    return titled


@dataclass(frozen=True, slots=True)
class LoadedAnswers:
    """태그 정답 한 벌이나 여러 벌과, DB에서 찾은 그 제목들. 정답마다 제목이 있다."""
    files: tuple[Path, ...]
    tag_set: TagSet
    titled: list[TitledAnswer]

    @property
    def file_names(self) -> list[str]:
        return [file.name for file in self.files]


def load_titled_answers(settings: Settings, answers_numbers: Sequence[int]) -> LoadedAnswers:
    """그 번호들의 정답과 제목을 읽어 한데 모은다. 제목이 DB에 없는 정답이 하나라도 있으면 멈춘다."""
    tag_set = load_tags(settings.tags_file)
    categories = load_categories(settings.categories_file)
    files = tuple(settings.tag_answers_file(number) for number in answers_numbers)
    titled: list[TitledAnswer] = []
    for answers_file in files:
        answers = load_tag_answers(answers_file, tag_set, categories).answers
        found = titled_answers(settings.db_file, answers)
        if len(found) < len(answers):
            raise TitlesNotStored(
                f"정답 {answers_file.name}의 {len(answers)}개 가운데 {len(answers) - len(found)}개는 제목이 이 DB에 "
                "없습니다. 있는 것만으로 하면 미리 정한 것과 다른 숫자가 나오므로 하지 않습니다 "
                "(정답을 뽑은 자료가 든 DB에서 실행합니다. docs/design.md 29번)")
        titled += found
    doc_ids = [item.answer.doc_id for item in titled]
    if len(set(doc_ids)) < len(doc_ids):
        raise InvalidTagAnswers(f"같은 문서가 정답 두 벌에 들어 있습니다: {', '.join(file.name for file in files)}")
    return LoadedAnswers(files, tag_set, titled)


def passes_line(counts: Counts) -> bool:
    """선을 넘었는가. 재현율이나 정밀도를 낼 수 없으면(붙인 것이나 붙어야 할 것이 없으면) 넘지 못한 것이다."""
    return (counts.recall is not None and counts.precision is not None
            and counts.recall >= RECALL_LINE and counts.precision >= PRECISION_LINE)


def _share(value: float | None) -> str:
    return "없음" if value is None else f"{value:.2f}"


def counts_text(counts: Counts) -> str:
    return (f"정밀도 {_share(counts.precision)}, 재현율 {_share(counts.recall)}, F1 {_share(counts.f1)} "
            f"(맞음 {counts.hit}, 놓침 {counts.missed}, 틀림 {counts.wrong})")


def counts_record(counts: Counts) -> dict:
    return {"hit": counts.hit, "missed": counts.missed, "wrong": counts.wrong,
            "precision": counts.precision, "recall": counts.recall, "f1": counts.f1}
