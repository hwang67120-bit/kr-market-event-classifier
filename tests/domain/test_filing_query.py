from datetime import date, datetime

import pytest

from kmec.domain.document import Document
from kmec.domain.filing_query import (
    FilingQuery,
    InvalidFilingQuery,
    is_same_company,
    search_filings,
)
from kmec.domain.label import Label

# 아래 회사, 제목, 날짜는 모두 시험용으로 지어낸 것이다.
RULE = "rule:v1"


def filing(number: int, company: str, day: int, title: str = "사업보고서") -> Document:
    return Document(f"dart:202601{day:02d}{number:06d}", "dart", "000001", company, title, date(2026, 1, day))


def labeled(document: Document, category: str | None) -> tuple[Document, Label | None]:
    return document, (Label(document.doc_id, RULE, category, 1) if category is not None else None)


GANA_5 = labeled(filing(1, "가나전자", 5), "financing")
GANA_6 = labeled(filing(2, "가나전자", 6), "other")
DARA_6 = labeled(filing(3, "다라화학", 6), "financing")
DARA_7 = labeled(filing(4, "다라화학", 7), "contract")
MABA_7 = labeled(filing(5, "마바건설", 7), None)          # 범주가 아직 붙지 않은 공시
FILINGS = [MABA_7, DARA_7, DARA_6, GANA_6, GANA_5]        # 새 것부터


def found_ids(query: FilingQuery, filings=FILINGS) -> list[str]:
    return [document.doc_id for document, _ in search_filings(query, filings).found]


def ids(*filings) -> list[str]:
    return [document.doc_id for document, _ in filings]


# ── 조건의 형식 ───────────────────────────────────────────────────────────────

def test_a_query_without_conditions_is_allowed():
    query = FilingQuery()
    assert (query.company, query.first_day, query.last_day, query.categories) == ("", None, None, ())
    assert query.names_company is False


@pytest.mark.parametrize("company", [None, 5, ["가나전자"]])
def test_company_must_be_text(company):
    with pytest.raises(InvalidFilingQuery):
        FilingQuery(company=company)


@pytest.mark.parametrize("day", ["2026-01-05", 20260105, datetime(2026, 1, 5, 9, 0)])
def test_days_must_be_dates_without_time(day):
    with pytest.raises(InvalidFilingQuery):
        FilingQuery(first_day=day)
    with pytest.raises(InvalidFilingQuery):
        FilingQuery(last_day=day)


def test_first_day_must_not_be_after_last_day():
    with pytest.raises(InvalidFilingQuery):
        FilingQuery(first_day=date(2026, 1, 7), last_day=date(2026, 1, 6))
    FilingQuery(first_day=date(2026, 1, 6), last_day=date(2026, 1, 6))      # 같은 날은 된다


@pytest.mark.parametrize("categories", [["financing"], "financing", ("financing", ""), (None,), ("financing", 3)])
def test_categories_must_be_a_tuple_of_keys(categories):
    with pytest.raises(InvalidFilingQuery):
        FilingQuery(categories=categories)


@pytest.mark.parametrize("company, names", [("", False), ("   ", False), ("가나전자", True), (" 가 나 ", True)])
def test_a_blank_company_is_no_condition(company, names):
    assert FilingQuery(company=company).names_company is names


# ── 회사 이름 견주기 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("wanted, corp_name, same", [
    ("가나전자", "가나전자", True),
    ("가나 전자", "가나전자", True),            # 공백은 무시한다
    ("가나전자", " 가나 전자 ", True),
    ("sk가나", "SK가나", True),                 # 영문 대소문자는 무시한다
    ("가나", "가나전자", False),                # 이름의 한 부분만으로는 같지 않다
    ("가나전자", "가나", False),
    ("가나전자우", "가나전자", False),
    ("다라화학", "가나전자", False),
])
def test_companies_are_the_same_only_when_the_whole_name_matches(wanted, corp_name, same):
    assert is_same_company(wanted, corp_name) is same


# ── 고르기 ────────────────────────────────────────────────────────────────────

def test_without_conditions_every_filing_is_found_in_the_order_given():
    searched = search_filings(FilingQuery(), FILINGS)
    assert searched.stored == 5
    assert searched.found == tuple(FILINGS)
    assert (searched.without_category, searched.similar_companies) == (0, ())


def test_nothing_stored_gives_nothing():
    searched = search_filings(FilingQuery(company="가나전자", categories=("financing",)), [])
    assert (searched.stored, searched.without_category, searched.found, searched.similar_companies) == (0, 0, (), ())


def test_company_condition_keeps_only_that_company():
    assert found_ids(FilingQuery(company="가나전자")) == ids(GANA_6, GANA_5)
    assert found_ids(FilingQuery(company="다라 화학")) == ids(DARA_7, DARA_6)


def test_day_conditions_include_both_ends():
    assert found_ids(FilingQuery(first_day=date(2026, 1, 6), last_day=date(2026, 1, 6))) == ids(DARA_6, GANA_6)
    assert found_ids(FilingQuery(first_day=date(2026, 1, 6), last_day=date(2026, 1, 7))) == \
        ids(MABA_7, DARA_7, DARA_6, GANA_6)


def test_one_sided_day_conditions():
    assert found_ids(FilingQuery(first_day=date(2026, 1, 7))) == ids(MABA_7, DARA_7)
    assert found_ids(FilingQuery(last_day=date(2026, 1, 5))) == ids(GANA_5)
    assert found_ids(FilingQuery(first_day=date(2026, 1, 8))) == []
    assert found_ids(FilingQuery(last_day=date(2026, 1, 4))) == []


def test_category_condition_keeps_filings_with_any_of_the_categories():
    assert found_ids(FilingQuery(categories=("financing",))) == ids(DARA_6, GANA_5)
    assert found_ids(FilingQuery(categories=("financing", "contract"))) == ids(DARA_7, DARA_6, GANA_5)
    assert found_ids(FilingQuery(categories=("legal",))) == []


def test_every_condition_must_hold_at_once():
    query = FilingQuery(company="다라화학", first_day=date(2026, 1, 6), last_day=date(2026, 1, 6),
                        categories=("financing", "contract"))
    assert found_ids(query) == ids(DARA_6)       # 7일의 수주는 날짜에서, 가나전자의 증자는 회사에서 걸러진다


def test_a_filing_without_a_label_is_found_when_no_category_is_asked():
    assert found_ids(FilingQuery(company="마바건설")) == ids(MABA_7)
    searched = search_filings(FilingQuery(company="마바건설"), FILINGS)
    assert searched.found == (MABA_7,) and searched.found[0][1] is None
    assert searched.without_category == 0


def test_a_filing_without_a_label_is_counted_apart_when_a_category_is_asked():
    searched = search_filings(FilingQuery(categories=("financing",)), FILINGS)
    assert searched.without_category == 1
    assert MABA_7 not in searched.found


def test_only_filings_passing_the_other_conditions_count_as_not_checked():
    """회사나 날짜에서 이미 걸러진 공시는, 범주가 없어도 '살피지 못한 것'으로 세지 않는다."""
    other_company = search_filings(FilingQuery(company="가나전자", categories=("financing",)), FILINGS)
    other_day = search_filings(FilingQuery(last_day=date(2026, 1, 6), categories=("financing",)), FILINGS)
    same_company = search_filings(FilingQuery(company="마바건설", categories=("financing",)), FILINGS)
    assert (other_company.without_category, other_day.without_category, same_company.without_category) == (0, 0, 1)
    assert same_company.found == ()


# ── 이름이 비슷한 회사 ────────────────────────────────────────────────────────

def test_a_part_of_a_name_finds_nothing_but_names_the_similar_companies():
    searched = search_filings(FilingQuery(company="전자"), FILINGS + [labeled(filing(6, "사아전자", 5), "other")])
    assert searched.found == ()
    assert searched.similar_companies == ("가나전자", "사아전자")       # 가나다순, 한 번씩


def test_similar_companies_ignore_spaces_and_case():
    filings = [labeled(filing(1, "SK 가나", 5), "other")]
    assert search_filings(FilingQuery(company="sk가"), filings).similar_companies == ("SK 가나",)


def test_no_similar_companies_when_the_exact_company_has_filings():
    filings = FILINGS + [labeled(filing(6, "가나전자우", 5), "other")]
    searched = search_filings(FilingQuery(company="가나전자"), filings)
    assert searched.similar_companies == ()
    assert found_ids(FilingQuery(company="가나전자"), filings) == ids(GANA_6, GANA_5)


def test_no_similar_companies_even_when_the_exact_company_fails_the_other_conditions():
    """그 회사의 공시가 있기는 한데 날짜가 맞지 않을 때, 다른 회사를 권하지 않는다."""
    filings = FILINGS + [labeled(filing(6, "가나전자우", 9), "other")]
    searched = search_filings(FilingQuery(company="가나전자", first_day=date(2026, 1, 9)), filings)
    assert (searched.found, searched.similar_companies) == ((), ())


def test_no_similar_companies_without_a_company_condition():
    assert search_filings(FilingQuery(categories=("legal",)), FILINGS).similar_companies == ()


def test_unrelated_names_are_not_similar():
    assert search_filings(FilingQuery(company="자차소프트"), FILINGS).similar_companies == ()


def test_every_similar_company_is_given_in_order():
    many = [labeled(filing(number, f"가나{number:02d}", 5), "other") for number in range(13, 0, -1)]
    similar = search_filings(FilingQuery(company="가나"), many).similar_companies
    assert similar == tuple(f"가나{number:02d}" for number in range(1, 14))
