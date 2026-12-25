"""표의 한 줄: 찾은 문서 하나를, 화면과 명령이 보여 줄 모양으로 묶은 것 (docs/design.md 26번의 조각 12, 27번).

공시·뉴스 도우미의 도구들은 찾은 것을 이 모양으로 돌려준다. 한 줄에 들어가는 것:

- 문서: 날짜, 회사, 제목, 원문 주소.
- 붙은 분류: 누가 붙였는지, 어떤 범주인지, 왜 그 범주인지(분류 근거). 아직 붙지 않았으면 없다.
- 붙은 태그: 뉴스에만 있다. 아직 붙여 보지 않았으면 없다.
- 제목이 그 회사를 이름으로 부르는지: 아니면 회사 이름을 붙여 보여 주지 않는다.

글은 모두 저장된 문서와 라벨에서 온다. 여기서 새로 지어내는 글은 없다.
"""
from dataclasses import dataclass

from kmec.domain.document import Document
from kmec.domain.evidence import Evidence
from kmec.domain.stocks import RELATION_NAMES, UNKNOWN
from kmec.domain.tags import Tag

COMPANY_NOT_NAMED = f"({RELATION_NAMES[UNKNOWN]})"   # 제목에 회사 이름이 없는 뉴스의 회사 자리에 적는 말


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
    tags: tuple[Tag, ...] | None = None            # 붙은 태그. 붙여 보지 않았으면 None, 붙여 봤는데 없었으면 ()
    is_company_named: bool = True                  # 제목이 그 회사를 이름으로 부르는가. 뉴스는 아닐 수 있다

    def __post_init__(self) -> None:
        if not isinstance(self.document, Document):
            raise InvalidResultRow(f"문서의 형식이 아닙니다: {self.document!r}")
        if self.classification is not None and not isinstance(self.classification, Classification):
            raise InvalidResultRow(f"분류의 형식이 아닙니다: {self.classification!r}")
        if self.tags is not None and not (isinstance(self.tags, tuple)
                                          and all(isinstance(tag, Tag) for tag in self.tags)):
            raise InvalidResultRow(f"태그는 태그의 묶음(tuple)이거나 없어야 합니다: {self.tags!r}")
        if not isinstance(self.is_company_named, bool):
            raise InvalidResultRow(f"회사를 이름으로 부르는지는 참/거짓이어야 합니다: {self.is_company_named!r}")

    @property
    def company(self) -> str:
        """보여 줄 회사 이름. 제목에 회사 이름이 없는 뉴스는 누구의 기사인지 모르므로 회사 이름을 붙이지 않는다."""
        return self.document.corp_name if self.is_company_named else COMPANY_NOT_NAMED
