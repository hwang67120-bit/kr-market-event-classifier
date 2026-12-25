"""DART의 회사 고유번호 파일에서 상장 회사를 읽고, 이름으로 회사를 찾는다 (docs/design.md 27번).

DART에서 한 회사의 공시만 받으려면 그 회사의 고유번호(8자리)가 있어야 한다.
고유번호는 DART가 주는 압축 파일 하나에 모든 회사 것이 들어 있다 (kmec.collect.dart 의 근거 참고).
여기서는 종목 코드가 있는 회사(상장 회사, 상장됐던 회사)만 쓴다. 문서는 종목 코드가 있어야 하기 때문이다.
"""
import io
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from xml.etree import ElementTree

from kmec.domain.document import STOCK_CODE_PATTERN

MAX_XML_BYTES = 300 * 1024 * 1024   # 압축을 푼 크기의 상한. 이보다 크면 읽지 않는다
_CORP_CODE = re.compile(r"[0-9]{8}")
_COMPANY_TAG = "list"               # XML에서 회사 하나를 담는 꼬리표


class InvalidCorpCodes(ValueError):
    """회사 고유번호 파일을 읽을 수 없다."""


@dataclass(frozen=True, slots=True)
class ListedCompany:
    corp_code: str      # DART 고유번호 (8자리)
    name: str           # 정식 명칭
    stock_code: str     # 종목 코드 (6자리)
    modified_on: str    # DART가 적은 최종 변경 일자 (YYYYMMDD). 없으면 빈 글


@dataclass(frozen=True, slots=True)
class CompanyMatch:
    """이름으로 회사를 찾은 결과."""
    company: ListedCompany | None       # 이름이나 종목 코드가 같은 회사. 없으면 None
    similar: tuple[str, ...] = ()       # 같은 회사가 없을 때, 그 말이 이름에 든 회사들 (가나다순)


def _squeezed(name: str) -> str:
    """견줄 때 쓰는 꼴: 공백을 모두 떼고 영문은 소문자로."""
    return "".join(name.split()).casefold()


def _text(company: ElementTree.Element, field: str) -> str:
    return (company.findtext(field) or "").strip()


def _listed_company(element: ElementTree.Element) -> ListedCompany | None:
    """XML의 회사 하나. 종목 코드가 없는 회사(상장되지 않은 회사)는 None."""
    corp_code, name, stock_code = (_text(element, field) for field in ("corp_code", "corp_name", "stock_code"))
    if not stock_code:
        return None
    if not _CORP_CODE.fullmatch(corp_code) or not name or not STOCK_CODE_PATTERN.fullmatch(stock_code):
        raise InvalidCorpCodes(f"회사 한 곳의 값이 형식에 맞지 않습니다: {corp_code!r}, {stock_code!r}")
    return ListedCompany(corp_code, name, stock_code, _text(element, "modify_date"))


def listed_companies_in(zip_bytes: bytes) -> tuple[ListedCompany, ...]:
    """DART가 준 압축 파일에서 종목 코드가 있는 회사만 꺼낸다."""
    companies: list[ListedCompany] = []
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            members = [info for info in archive.infolist() if info.filename.lower().endswith(".xml")]
            if len(members) != 1:
                raise InvalidCorpCodes(f"압축 파일 안에 XML 파일이 하나여야 합니다: {archive.namelist()[:5]}")
            if members[0].file_size > MAX_XML_BYTES:
                raise InvalidCorpCodes(f"압축을 푼 크기가 너무 큽니다: {members[0].file_size}바이트")
            with archive.open(members[0]) as xml_file:
                for _, element in ElementTree.iterparse(xml_file):
                    if element.tag != _COMPANY_TAG:
                        continue
                    company = _listed_company(element)
                    if company is not None:
                        companies.append(company)
                    element.clear()   # 다 읽은 회사는 비워 메모리를 아낀다
    except (zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise InvalidCorpCodes(f"회사 고유번호 파일을 읽을 수 없습니다 ({type(error).__name__})") from None
    if not companies:
        raise InvalidCorpCodes("회사 고유번호 파일에 종목 코드가 있는 회사가 없습니다")
    return tuple(companies)


def find_listed_company(companies: Sequence[ListedCompany], name: str, stock_code: str = "") -> CompanyMatch:
    """이름(또는 종목 코드)으로 회사 하나를 찾는다.

    종목 코드를 주면 종목 코드로 먼저 찾는다. 이름은 전체가 같아야 한다 (공백과 영문 대소문자는 무시).
    "삼성"은 "삼성전자"와 같지 않다. 같은 것이 여럿이면(이름을 물려받은 옛 회사) 가장 늦게 바뀐 것을 고른다.
    같은 회사가 없으면, 그 말이 이름에 든 회사들을 따로 알려 준다.
    """
    wanted = _squeezed(name)
    same = [company for company in companies if stock_code and company.stock_code == stock_code]
    if not same and wanted:
        same = [company for company in companies if _squeezed(company.name) == wanted]
    if same:
        return CompanyMatch(max(same, key=lambda company: company.modified_on))
    similar = sorted({company.name for company in companies if wanted and wanted in _squeezed(company.name)})
    return CompanyMatch(None, tuple(similar))
