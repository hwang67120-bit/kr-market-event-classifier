"""표의 한 줄: 찾은 문서 하나를, 화면과 명령이 보여 줄 모양으로 묶은 것 (docs/design.md 26번의 조각 12, 27번).

공시·뉴스 도우미의 도구들은 찾은 것을 이 모양으로 돌려준다. 한 줄에 들어가는 것:

- 문서: 날짜, 회사, 제목, 원문 주소.
- 붙은 분류: 누가 붙였는지, 어떤 범주인지, 왜 그 범주인지(분류 근거). 아직 붙지 않았으면 없다.

글은 모두 저장된 문서와 라벨에서 온다. 여기서 새로 지어내는 글은 없다.
"""
from dataclasses import dataclass

from kmec.domain.document import Document
from kmec.domain.evidence import Evidence


class InvalidResultRow(ValueError):
    """표의 한 줄의 값이 형식에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Classification:
    """문서에 붙은 분류 하나."""
    labeler: str          # 분류를 붙인 쪽. 예: "rule:v1"
    category: str         # 범주 키
    category_name: str    # 범주 이름. 화면에 보이는 말
    evidence: Evidence    # 분류 근거

    def __post_init__(self) -> None:
        for name, value in (("분류를 붙인 쪽", self.labeler), ("범주 키", self.category),
                            ("범주 이름", self.category_name)):
            if not isinstance(value, str) or not value.strip():
                raise InvalidResultRow(f"{name}이(가) 비어 있습니다: {value!r}")
        if not isinstance(self.evidence, Evidence):
            raise InvalidResultRow(f"분류 근거의 형식이 아닙니다: {self.evidence!r}")


@dataclass(frozen=True, slots=True)
class ResultRow:
    document: Document
    classification: Classification | None = None   # 아직 분류가 붙지 않았으면 None

    def __post_init__(self) -> None:
        if not isinstance(self.document, Document):
            raise InvalidResultRow(f"문서의 형식이 아닙니다: {self.document!r}")
        if self.classification is not None and not isinstance(self.classification, Classification):
            raise InvalidResultRow(f"분류의 형식이 아닙니다: {self.classification!r}")
