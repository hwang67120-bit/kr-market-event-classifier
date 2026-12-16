"""라벨 한 건의 형식: 어떤 문서에, 누가, 어떤 범주를 붙였나 (docs/design.md 4번).

'누가'를 라벨러라고 부른다. 규칙, LLM, 사람이 모두 라벨러다.
라벨러 이름에는 조건을 넣는다. 예: "rule:v1"(규칙 1판), "llm:qwen2.5-7b:p2"(모델과 프롬프트 판).
조건이 바뀌면 다른 라벨러가 되므로, 예전 라벨을 지우지 않고 나란히 둘 수 있다.
"""
import re
from dataclasses import dataclass

_LABELER = re.compile(r"[a-z][a-z0-9_.:\-]*")
_CATEGORY = re.compile(r"[a-z][a-z0-9_]*")


class InvalidLabel(ValueError):
    """라벨의 값이 형식에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Label:
    doc_id: str
    labeler: str
    category: str             # 범주 키. 모델의 답을 읽지 못했으면 "parse_fail"
    category_version: int     # 어느 판의 범주 목록으로 붙였나
    evidence: str | None = None   # 근거. 규칙이면 걸린 낱말, 모델이면 답 원문

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, str) or not self.doc_id.strip():
            raise InvalidLabel("문서 번호가 비어 있습니다")
        if not isinstance(self.labeler, str) or not _LABELER.fullmatch(self.labeler):
            raise InvalidLabel(
                f"라벨러 이름은 영문 소문자로 시작하고 소문자·숫자와 _ . : - 만 씁니다: {self.labeler!r}"
            )
        if not isinstance(self.category, str) or not _CATEGORY.fullmatch(self.category):
            raise InvalidLabel(f"범주 키의 모양이 아닙니다: {self.category!r}")
        version = self.category_version
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise InvalidLabel(f"범주 판 번호는 1 이상의 정수여야 합니다: {version!r}")
        if self.evidence is not None and not isinstance(self.evidence, str):
            raise InvalidLabel("근거는 글자이거나 비어 있어야 합니다")
