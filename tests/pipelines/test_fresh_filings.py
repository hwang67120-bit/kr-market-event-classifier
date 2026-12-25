"""공시를 새로 받아 찾기. 인터넷을 쓰지 않는다. DART는 정해 둔 것을 주는 가짜가 대신한다.

아래 회사, 번호, 제목은 모두 지어낸 것이다.
"""
from datetime import date, timedelta
from pathlib import Path

import pytest
from fake_dart import item

from kmec.collect.dart import RecentFilings
from kmec.domain.categories import load_categories
from kmec.domain.corp_codes import ListedCompany
from kmec.domain.filing_query import FilingQuery
from kmec.label.rules import load_rules
from kmec.pipelines.fresh_filings import (
    DAYS_ASKED_WITHOUT_COMPANY,
    DAYS_BACK_WITH_COMPANY,
    MAX_DAYS_WITHOUT_COMPANY,
    FreshFilings,
    PeriodTooLong,
    UnknownCompany,
    find_fresh_filings,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CATEGORIES = load_categories(CONFIGS / "categories.toml")
RULES = load_rules(CONFIGS / "label_rules.toml", CATEGORIES)
TODAY = date(2026, 12, 10)
DAY = date(2026, 12, 8)
COMPANIES = (
    ListedCompany("00000007", "시험회사칠 주식회사", "000007", "20260101"),   # DART가 공시에 적는 이름과 다르다
    ListedCompany("00000008", "시험회사8", "000008", "20260101"),
    ListedCompany("00000009", "시험회사9", "000009", "20260101"),
)
DIVIDEND, RIGHTS_ISSUE, SUPPLY = "현금ㆍ현물배당결정", "주요사항보고서(유상증자결정)", "단일판매ㆍ공급계약체결"


class FakeSource:
    """받은 물음을 적어 두고, 정해 둔 공시를 돌려주는 가짜 DART 수집기."""

    def __init__(self, items=(), *, reported_total=None, total_pages=1):
        self.items = tuple(items)
        self.reported_total = len(self.items) if reported_total is None else reported_total
        self.total_pages = total_pages
        self.calls: list[dict] = []
        self.requests_made = 0

    def fetch_recent(self, first, last, *, corp_code="", max_pages=1):
        self.calls.append({"first": first, "last": last, "corp_code": corp_code, "max_pages": max_pages})
        pages = min(self.total_pages, max_pages)
        self.requests_made += pages
        return RecentFilings(self.items, self.reported_total, pages, self.total_pages)


def fresh(source, max_pages=20) -> FreshFilings:
    return FreshFilings(source, COMPANIES, RULES, max_pages)


def find(source, query, *, stock_code="", max_rows=10, max_pages=20):
    return find_fresh_filings(fresh(source, max_pages), query, stock_code, TODAY, CATEGORIES, max_rows)


# ── 회사를 말했을 때 ──────────────────────────────────────────────────────────

def test_a_named_company_is_asked_by_its_corp_code_with_one_request_for_the_last_year():
    source = FakeSource([item(DAY, 7, report_nm=DIVIDEND)])

    found = find(source, FilingQuery("시험회사8"))

    assert source.calls == [{"first": TODAY - timedelta(days=DAYS_BACK_WITH_COMPANY), "last": TODAY,
                             "corp_code": "00000008", "max_pages": 1}]
    assert (found.company.name, found.first_day, found.last_day) == ("시험회사8", date(2025, 12, 10), TODAY)
    assert (found.received, found.pages, found.complete) == (1, 1, True)


def test_the_company_is_not_filtered_again_by_the_name_dart_writes_on_the_filing():
    """DART는 고유번호로 이미 걸러 준다. 공시에 적힌 이름(종목명)은 정식 명칭과 달라도 된다."""
    source = FakeSource([item(DAY, 7, report_nm=DIVIDEND)])           # 공시에는 "시험회사7"로 적혀 온다

    found = find(source, FilingQuery("시험회사칠 주식회사"))

    assert [row.company for row in found.rows] == ["시험회사7"] and found.found_count == 1
    assert found.query.company == "시험회사칠 주식회사"


def test_the_stock_code_finds_the_company_whatever_it_was_called():
    source = FakeSource()

    found = find(source, FilingQuery("칠전자"), stock_code="000007")

    assert source.calls[0]["corp_code"] == "00000007"
    assert (found.company.name, found.query.company) == ("시험회사칠 주식회사", "시험회사칠 주식회사")


def test_an_unknown_company_is_not_asked_and_similar_names_are_told():
    source = FakeSource()

    with pytest.raises(UnknownCompany) as raised:
        find(source, FilingQuery("시험회사"))

    assert (raised.value.name, raised.value.similar) == ("시험회사", ("시험회사8", "시험회사9", "시험회사칠 주식회사"))
    assert source.calls == []


def test_a_named_company_may_be_asked_over_any_period():
    source = FakeSource()

    find(source, FilingQuery("시험회사8", date(2020, 1, 1), date(2026, 12, 1)))

    assert (source.calls[0]["first"], source.calls[0]["last"]) == (date(2020, 1, 1), date(2026, 12, 1))


# ── 회사를 말하지 않았을 때 ───────────────────────────────────────────────────

def test_without_a_company_the_last_seven_days_are_asked_up_to_the_page_limit():
    source = FakeSource()

    found = find(source, FilingQuery(), max_pages=4)

    assert DAYS_ASKED_WITHOUT_COMPANY == 7
    assert source.calls == [{"first": date(2026, 12, 4), "last": TODAY, "corp_code": "", "max_pages": 4}]
    assert (found.company, found.first_day, found.last_day) == (None, date(2026, 12, 4), TODAY)


@pytest.mark.parametrize("first_day, last_day, asked", [
    (DAY, DAY, (DAY, DAY)),
    (DAY, None, (DAY, TODAY)),                                            # 끝날을 말하지 않으면 오늘까지
    (None, DAY, (DAY - timedelta(days=6), DAY)),                          # 첫날을 말하지 않으면 끝날까지 7일
    (date(2026, 12, 20), None, (date(2026, 12, 20), date(2026, 12, 20))),  # 오늘보다 뒤의 날을 물어도 뒤집히지 않는다
])
def test_the_days_that_were_said_are_asked_as_they_are(first_day, last_day, asked):
    source = FakeSource()

    find(source, FilingQuery("", first_day, last_day))

    assert (source.calls[0]["first"], source.calls[0]["last"]) == asked


def test_without_a_company_ninety_days_can_be_asked_and_no_more():
    assert MAX_DAYS_WITHOUT_COMPANY == 90
    source = FakeSource()
    find(source, FilingQuery("", TODAY - timedelta(days=90), TODAY))
    assert len(source.calls) == 1

    with pytest.raises(PeriodTooLong, match="90일까지만"):
        find(source, FilingQuery("", TODAY - timedelta(days=91), TODAY))
    assert len(source.calls) == 1                                        # 묻지 않았다


# ── 받은 것에서 찾기 ──────────────────────────────────────────────────────────

def test_received_filings_get_a_category_from_the_rules_and_a_link_and_stay_newest_first():
    source = FakeSource([item(date(2026, 12, 9), 8, report_nm=RIGHTS_ISSUE), item(DAY, 7, report_nm=DIVIDEND)])

    found = find(source, FilingQuery())

    assert [(row.document.pub_date, row.company, row.document.title) for row in found.rows] == [
        (date(2026, 12, 9), "시험회사8", RIGHTS_ISSUE), (DAY, "시험회사7", DIVIDEND)]
    assert [row.classification.category for row in found.rows] == ["financing", "shareholder_return"]
    assert {row.classification.labeler for row in found.rows} == {RULES.labeler} == {found.labeler}
    assert [row.document.source_url for row in found.rows] == [
        "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261209000008",
        "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261208000007"]
    assert {row.document.source for row in found.rows} == {"dart"}


def test_the_kind_of_event_and_the_days_are_applied_to_what_was_received():
    source = FakeSource([item(date(2026, 12, 9), 1, report_nm=DIVIDEND), item(DAY, 2, report_nm=SUPPLY),
                         item(DAY, 3, report_nm=DIVIDEND)])

    by_kind = find(source, FilingQuery(categories=("shareholder_return",)))
    by_day_and_kind = find(source, FilingQuery("", DAY, DAY, ("shareholder_return", "contract")))

    assert [row.company for row in by_kind.rows] == ["시험회사1", "시험회사3"] and by_kind.received == 3
    assert [row.company for row in by_day_and_kind.rows] == ["시험회사2", "시험회사3"]


def test_filings_without_a_stock_code_are_left_out_and_counted():
    unlisted = item(DAY, 5, report_nm=DIVIDEND) | {"stock_code": ""}
    source = FakeSource([item(DAY, 4, report_nm=DIVIDEND), unlisted])

    found = find(source, FilingQuery())

    assert (found.received, found.not_documents, found.found_count) == (2, 1, 1)
    assert [row.company for row in found.rows] == ["시험회사4"]


def test_more_matches_than_rows_are_counted_and_the_newest_are_shown():
    source = FakeSource([item(DAY, number, report_nm=DIVIDEND) for number in range(9, 0, -1)])

    found = find(source, FilingQuery(), max_rows=3)

    assert (found.found_count, len(found.rows)) == (9, 3)
    assert [row.company for row in found.rows] == ["시험회사9", "시험회사8", "시험회사7"]


def test_nothing_received_is_an_answer_not_an_error():
    found = find(FakeSource(), FilingQuery("시험회사8"))

    assert (found.received, found.found_count, found.rows) == (0, 0, ())
    assert (found.oldest_received, found.complete) == (None, True)


# ── 다 받지 못했을 때 ─────────────────────────────────────────────────────────

def test_an_incomplete_fetch_says_how_far_back_it_reached():
    source = FakeSource([item(date(2026, 12, 10), 3), item(date(2026, 12, 9), 2), item(date(2026, 12, 9), 1)],
                        reported_total=950, total_pages=10)

    found = find(source, FilingQuery(), max_pages=2)

    assert (found.complete, found.reported_total, found.received, found.pages) == (False, 950, 3, 2)
    assert found.oldest_received == date(2026, 12, 9)


def test_the_requests_are_counted_by_the_source():
    source = FakeSource(total_pages=10)
    files = fresh(source, max_pages=3)

    find_fresh_filings(files, FilingQuery(), "", TODAY, CATEGORIES, 10)
    find_fresh_filings(files, FilingQuery("시험회사8"), "", TODAY, CATEGORIES, 10)

    assert files.source.requests_made == 4                               # 회사 없이 3쪽, 회사를 말해 1쪽
