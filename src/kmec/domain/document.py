"""문서 한 건의 형식. 공시와 뉴스를 같은 모양으로 맞춘다 (docs/design.md 3번).

뒤 단계(라벨, 학습, 평가, 화면)는 이 형식만 알면 되고 출처별 차이를 몰라도 된다.
"""
import hashlib
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time

from kmec.domain.stocks import STOCK_CODE_PATTERN
from kmec.domain.web_address import is_safe_web_address

SOURCES = ("dart", "news")

# DART 접수번호는 숫자 14자리다 (금융감독원 OPENDART 개발가이드의 공시검색, 2026-12-23에 읽음).
RCEPT_NO = re.compile(r"[0-9]{14}")


class InvalidDocument(ValueError):
    """문서의 값이 형식에 맞지 않는다."""


def dart_doc_id(rcept_no: str) -> str:
    """공시의 문서 번호. 접수번호를 그대로 쓴다."""
    if not isinstance(rcept_no, str) or not RCEPT_NO.fullmatch(rcept_no):
        raise InvalidDocument(f"접수번호는 숫자 14자리여야 합니다: {rcept_no!r}")
    return f"dart:{rcept_no}"


def news_doc_id(stock_code: str, link: str) -> str:
    """뉴스의 문서 번호. 종목과 링크가 같으면 번호도 같다.

    같은 기사가 두 종목의 검색에 걸리면 종목마다 문서가 하나씩 생긴다.
    """
    if not isinstance(stock_code, str) or not STOCK_CODE_PATTERN.fullmatch(stock_code):
        raise InvalidDocument(f"종목 코드는 6자리여야 합니다: {stock_code!r}")
    if not isinstance(link, str) or not link.strip():
        raise InvalidDocument("뉴스 링크가 비어 있습니다")
    digest = hashlib.sha256(link.strip().encode("utf-8")).hexdigest()
    return f"news:{stock_code}:{digest[:16]}"


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    source: str
    stock_code: str
    corp_name: str
    title: str
    pub_date: date
    pub_time: time | None = None  # DART는 날짜만 준다
    # 원문 주소: 받아 온 곳에서 이 문서를 다시 열어 볼 주소 (kmec.domain.source_url).
    # 저장된 문서를 읽을 때 원본 키로 만들어 채운다. 그전이거나 안전한 주소를 만들 수 없으면 None.
    # 원본 키에서 나오는 값이라, 두 문서가 같은지 견줄 때는 보지 않는다.
    source_url: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise InvalidDocument(f"출처는 {SOURCES} 중 하나여야 합니다: {self.source!r}")
        prefix = f"{self.source}:"
        if not isinstance(self.doc_id, str) or len(self.doc_id) <= len(prefix) \
                or not self.doc_id.startswith(prefix):
            raise InvalidDocument(
                f"문서 번호는 '{prefix}'로 시작하고 뒤에 값이 있어야 합니다: {self.doc_id!r}"
            )
        if not isinstance(self.stock_code, str) or not STOCK_CODE_PATTERN.fullmatch(self.stock_code):
            raise InvalidDocument(f"종목 코드는 6자리여야 합니다: {self.stock_code!r}")
        for field_name in ("corp_name", "title"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise InvalidDocument(f"{field_name}이 비어 있습니다 ({self.doc_id})")
        # datetime은 date의 하위 형식이라 따로 막는다. 기간은 날짜만으로 정한다.
        if not isinstance(self.pub_date, date) or isinstance(self.pub_date, datetime):
            raise InvalidDocument(f"pub_date는 날짜여야 합니다: {self.pub_date!r}")
        if self.pub_time is not None and not isinstance(self.pub_time, time):
            raise InvalidDocument(f"pub_time은 시각이거나 없어야 합니다: {self.pub_time!r}")
        if self.source_url is not None and not is_safe_web_address(self.source_url):
            raise InvalidDocument(f"원문 주소는 브라우저로 열어도 되는 웹 주소이거나 없어야 합니다 ({self.doc_id})")
