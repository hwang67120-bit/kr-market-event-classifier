"""DART의 회사 고유번호 파일 읽기와 회사 찾기. 아래 회사와 번호는 모두 지어낸 것이다."""
import io
import zipfile

import pytest
from fake_dart import corp_code_file

from kmec.domain import corp_codes
from kmec.domain.corp_codes import (
    CompanyMatch,
    InvalidCorpCodes,
    ListedCompany,
    find_listed_company,
    listed_companies_in,
)


def packed(xml: str | bytes, member: str = "CORPCODE.xml") -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(member, xml)
    return stream.getvalue()


def entry(corp_code: str, name: str, stock_code: str, modified: str = "20260101") -> str:
    return (f"<list><corp_code>{corp_code}</corp_code><corp_name>{name}</corp_name>"
            f"<stock_code>{stock_code}</stock_code><modify_date>{modified}</modify_date></list>")


# ── 파일 읽기 ─────────────────────────────────────────────────────────────────

def test_only_companies_with_a_stock_code_are_read():
    companies = listed_companies_in(corp_code_file(
        ("00000001", "가나전자", "000001"), ("00000002", "비상장회사", ""), ("00000003", "다라화학", "00000A")))
    assert [(company.corp_code, company.name, company.stock_code) for company in companies] == [
        ("00000001", "가나전자", "000001"), ("00000003", "다라화학", "00000A")]


def test_a_company_keeps_the_day_it_was_last_changed():
    companies = listed_companies_in(packed(f"<result>{entry('00000001', '가나전자', '000001', '20261203')}</result>"))
    assert companies == (ListedCompany("00000001", "가나전자", "000001", "20261203"),)


def test_values_are_trimmed_and_a_missing_change_day_is_empty():
    xml = ("<result><list><corp_code> 00000001 </corp_code><corp_name> 가나전자 </corp_name>"
           "<stock_code> 000001 </stock_code></list></result>")
    assert listed_companies_in(packed(xml)) == (ListedCompany("00000001", "가나전자", "000001", ""),)


def test_the_xml_file_may_have_any_name_and_letter_case():
    assert listed_companies_in(corp_code_file(("00000001", "가나전자", "000001"), member="Corp.XML"))


@pytest.mark.parametrize("zip_bytes, said", [
    (b"not a zip", "읽을 수 없습니다"),
    (b"", "읽을 수 없습니다"),
    (packed("<result><list>"), "읽을 수 없습니다"),
    (packed("<result></result>", member="readme.txt"), "XML 파일이 하나여야"),
    (packed("<result></result>"), "종목 코드가 있는 회사가 없습니다"),
    (packed(f"<result>{entry('00000001', '비상장회사', ' ')}</result>"), "종목 코드가 있는 회사가 없습니다"),
    (packed(f"<result>{entry('1234567', '가나전자', '000001')}</result>"), "형식에 맞지 않습니다"),
    (packed(f"<result>{entry('00000001', '', '000001')}</result>"), "형식에 맞지 않습니다"),
    (packed(f"<result>{entry('00000001', '가나전자', '00001')}</result>"), "형식에 맞지 않습니다"),
])
def test_a_file_that_cannot_be_used_is_rejected(zip_bytes, said):
    with pytest.raises(InvalidCorpCodes, match=said):
        listed_companies_in(zip_bytes)


def test_two_xml_files_in_the_archive_are_rejected():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("a.xml", "<result></result>")
        archive.writestr("b.xml", "<result></result>")
    with pytest.raises(InvalidCorpCodes, match="XML 파일이 하나여야"):
        listed_companies_in(stream.getvalue())


def test_an_archive_that_unpacks_too_large_is_not_read(monkeypatch):
    """작게 눌러 보낸 아주 큰 파일을 풀다가 메모리를 다 쓰지 않도록, 푼 크기를 먼저 본다."""
    zip_bytes = corp_code_file(("00000001", "가나전자", "000001"))
    assert listed_companies_in(zip_bytes)
    monkeypatch.setattr(corp_codes, "MAX_XML_BYTES", 10)
    with pytest.raises(InvalidCorpCodes, match="너무 큽니다"):
        listed_companies_in(zip_bytes)


def test_the_error_does_not_carry_the_file_contents():
    with pytest.raises(InvalidCorpCodes) as raised:
        listed_companies_in(packed("<result><list><corp_name>비밀스런이름"))
    assert "비밀스런이름" not in str(raised.value) and raised.value.__cause__ is None


# ── 회사 찾기 ─────────────────────────────────────────────────────────────────

COMPANIES = (
    ListedCompany("00000001", "가나전자", "000001", "20260101"),
    ListedCompany("00000002", "가나전자우", "000002", "20260101"),
    ListedCompany("00000003", "SK 다라", "000003", "20260101"),
    ListedCompany("00000004", "마바건설", "000004", "20200101"),    # 이름을 물려준 옛 회사
    ListedCompany("00000005", "마바건설", "000005", "20260601"),
)


@pytest.mark.parametrize("name, corp_code", [
    ("가나전자", "00000001"), (" 가나 전자 ", "00000001"), ("sk다라", "00000003"), ("SK 다라", "00000003"),
])
def test_a_company_is_found_by_its_whole_name_ignoring_spaces_and_letter_case(name, corp_code):
    assert find_listed_company(COMPANIES, name).company.corp_code == corp_code


def test_the_whole_name_must_match_and_similar_names_are_told_apart():
    """ "가나"는 "가나전자"가 아니다. 같은 회사가 없으면, 이름에 그 말이 든 회사들을 가나다순으로 알려 준다."""
    assert find_listed_company(COMPANIES, "가나") == CompanyMatch(None, ("가나전자", "가나전자우"))
    assert find_listed_company(COMPANIES, "하하") == CompanyMatch(None, ())


def test_of_two_companies_with_one_name_the_one_changed_last_is_picked():
    assert find_listed_company(COMPANIES, "마바건설").company.corp_code == "00000005"
    assert find_listed_company(tuple(reversed(COMPANIES)), "마바건설").company.corp_code == "00000005"


def test_the_stock_code_comes_before_the_name():
    """종목 목록의 종목은 줄인 이름으로 불러도 종목 코드로 찾는다."""
    assert find_listed_company(COMPANIES, "가전", "000001").company.name == "가나전자"
    assert find_listed_company(COMPANIES, "마바건설", "000004").company.corp_code == "00000004"


def test_an_unknown_stock_code_falls_back_to_the_name():
    assert find_listed_company(COMPANIES, "가나전자", "999999").company.corp_code == "00000001"


def test_an_empty_name_finds_nothing_and_lists_nothing():
    assert find_listed_company(COMPANIES, "") == CompanyMatch(None, ())
    assert find_listed_company(COMPANIES, "   ") == CompanyMatch(None, ())


def test_similar_names_are_listed_once_each():
    assert find_listed_company(COMPANIES, "마바").similar == ("마바건설",)


def test_similar_names_come_in_dictionary_order_whatever_order_the_file_had():
    names = ["하나바이오", "가하나", "하나금속", "나하나전자", "하나", "다하나"]
    companies = tuple(ListedCompany(f"{n:08d}", name, f"{n:06d}", "20260101") for n, name in enumerate(names, 1))
    assert find_listed_company(companies, "하나 ").company.name == "하나"
    assert find_listed_company(companies, "하나바").similar == ("하나바이오",)
    assert find_listed_company(companies, "나").company is None
    assert find_listed_company(companies, "나").similar == tuple(sorted(names))
