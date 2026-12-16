from datetime import date, datetime, timedelta, timezone

import pytest

from fake_dart import item
from kmec.collect.normalize import Exclusion, clean_text, dart_document, normalize
from kmec.domain.document import Document
from kmec.store.db import (
    Conflict,
    add_document,
    connect,
    count_documents,
    count_excluded,
    excluded_by_reason,
    get_document,
    iter_documents,
)
from kmec.store.raw_files import append_raw

D1, D2 = date(2026, 1, 2), date(2026, 1, 5)
T1 = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)
T2 = T1 + timedelta(days=1)


@pytest.fixture
def raw_dir(tmp_path):
    return tmp_path / "raw"


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


def store(raw_dir, day, items, fetched_at=T1):
    append_raw(raw_dir, "dart", day, [(i["rcept_no"], i) for i in items], fetched_at)


# ── 한 건 바꾸기 ──────────────────────────────────────────────────────────────

def test_a_filing_becomes_a_document():
    payload = item(D1, 7, report_nm="단일판매ㆍ공급계약체결")
    assert dart_document(payload["rcept_no"], payload) == Document(
        doc_id="dart:20260102000007", source="dart", stock_code="000007",
        corp_name="시험회사7", title="단일판매ㆍ공급계약체결", pub_date=D1)


def test_text_is_tidied_but_not_rewritten():
    assert clean_text("  주요사항보고서(유상증자결정)   \n") == "주요사항보고서(유상증자결정)"
    assert clean_text("분기보고서 \t (2025.09)") == "분기보고서 (2025.09)"
    payload = {**item(D1, 7), "report_nm": "  [기재정정]주요사항보고서   (유상증자결정)  ",
               "corp_name": " 시험  회사 "}
    document = dart_document(payload["rcept_no"], payload)
    assert document.title == "[기재정정]주요사항보고서 (유상증자결정)"   # 정정 표시는 그대로 둔다
    assert document.corp_name == "시험 회사"


@pytest.mark.parametrize("change, reason", [
    ({"stock_code": ""}, "no_stock_code"),            # 상장되지 않은 회사
    ({"stock_code": "   "}, "no_stock_code"),
    ({"stock_code": "12345"}, "invalid_document"),    # 5자리
    ({"report_nm": "   "}, "empty_title"),
    ({"corp_name": ""}, "empty_corp_name"),
    ({"rcept_dt": "20261301"}, "invalid_date"),       # 13월
    ({"rcept_dt": "2026-01-02"}, "invalid_date"),
    ({"report_nm": None}, "missing_field"),
    ({"stock_code": 5930}, "missing_field"),          # 글자가 아님
    ({"rcept_no": "20260102999999"}, "key_mismatch"),
])
def test_a_filing_that_cannot_be_a_document_gets_a_reason(change, reason):
    payload = item(D1, 7)
    outcome = dart_document(payload["rcept_no"], {**payload, **change})
    assert isinstance(outcome, Exclusion) and outcome.reason == reason


def test_a_missing_field_is_named():
    payload = item(D1, 7)
    del payload["corp_name"]
    assert dart_document("20260102000007", payload) == Exclusion("missing_field", "corp_name")


# ── 전체 정제 ─────────────────────────────────────────────────────────────────

def test_every_raw_record_becomes_a_document_or_an_exclusion(raw_dir, conn):
    store(raw_dir, D1, [item(D1, 1), item(D1, 2), {**item(D1, 3), "stock_code": ""}])
    store(raw_dir, D2, [item(D2, 4), {**item(D2, 5), "report_nm": " "}])
    result = normalize(conn, raw_dir, "dart")
    assert (result.raw_records, result.raw_keys) == (5, 5)
    assert (result.documents_new, result.excluded_new) == (3, 2)
    assert result.excluded_by_reason == {"no_stock_code": 1, "empty_title": 1}
    assert count_documents(conn, "dart") == 3 and count_excluded(conn, "dart") == 2
    assert result.raw_keys == count_documents(conn, "dart") + count_excluded(conn, "dart")
    assert [d.doc_id for d in iter_documents(conn)] == [
        "dart:20260102000001", "dart:20260102000002", "dart:20260105000004"]


def test_running_again_changes_nothing(raw_dir, conn):
    store(raw_dir, D1, [item(D1, 1), {**item(D1, 2), "stock_code": ""}])
    normalize(conn, raw_dir, "dart")
    before = list(iter_documents(conn))
    again = normalize(conn, raw_dir, "dart")
    assert (again.documents_new, again.documents_existing) == (0, 1)
    assert (again.excluded_new, again.excluded_existing) == (0, 1)
    assert again.excluded_by_reason == {"no_stock_code": 1}
    assert list(iter_documents(conn)) == before


def test_new_raw_days_are_added_on_the_next_run(raw_dir, conn):
    store(raw_dir, D1, [item(D1, 1)])
    normalize(conn, raw_dir, "dart")
    store(raw_dir, D2, [item(D2, 2)])
    later = normalize(conn, raw_dir, "dart")
    assert (later.documents_new, later.documents_existing) == (1, 1)
    assert count_documents(conn, "dart") == 2


def test_the_first_received_version_makes_the_document(raw_dir, conn):
    """받은 뒤 내용이 바뀌어 다시 저장된 원본은 문서를 바꾸지 않고 건수만 센다."""
    first = item(D1, 1, report_nm="주요사항보고서")
    store(raw_dir, D1, [first], T1)
    store(raw_dir, D1, [{**first, "rm": "정"}], T2)                           # 비고만 바뀜
    store(raw_dir, D1, [{**first, "report_nm": "다른 제목"}], T2 + timedelta(days=1))
    result = normalize(conn, raw_dir, "dart")
    assert (result.raw_records, result.raw_keys, result.later_versions) == (3, 1, 2)
    assert get_document(conn, "dart:20260102000001").title == "주요사항보고서"
    assert count_documents(conn, "dart") == 1


def test_a_later_version_does_not_rescue_an_excluded_record(raw_dir, conn):
    broken = {**item(D1, 1), "report_nm": ""}
    store(raw_dir, D1, [broken], T1)
    store(raw_dir, D1, [{**broken, "report_nm": "뒤늦게 채워진 제목"}], T2)
    result = normalize(conn, raw_dir, "dart")
    assert (result.documents_new, result.excluded_new, result.later_versions) == (0, 1, 1)
    assert excluded_by_reason(conn, "dart") == {"empty_title": 1}


def test_a_correction_filing_is_its_own_document(raw_dir, conn):
    """정정 공시는 새 접수번호로 온다. 원래 공시와 따로 문서 한 건이 된다."""
    original = item(D1, 1, report_nm="단일판매ㆍ공급계약체결")
    correction = {**item(D2, 9, report_nm="[기재정정]단일판매ㆍ공급계약체결"),
                  "stock_code": original["stock_code"], "corp_name": original["corp_name"]}
    store(raw_dir, D1, [original])
    store(raw_dir, D2, [correction])
    normalize(conn, raw_dir, "dart")
    assert [d.title for d in iter_documents(conn)] == [
        "단일판매ㆍ공급계약체결", "[기재정정]단일판매ㆍ공급계약체결"]


def test_all_stocks_are_kept(raw_dir, conn):
    """종목을 골라 내는 일은 정제에서 하지 않는다."""
    store(raw_dir, D1, [item(D1, number) for number in range(1, 31)])
    normalize(conn, raw_dir, "dart")
    assert len({d.stock_code for d in iter_documents(conn)}) == 30


def test_a_conflict_stops_the_run_and_that_day_is_not_half_written(raw_dir, conn):
    store(raw_dir, D1, [item(D1, 1)])
    store(raw_dir, D2, [item(D2, 2), item(D2, 3), item(D2, 4)])
    # 둘째 날의 가운데 건과 번호는 같고 내용이 다른 문서가 이미 들어 있는 상황
    add_document(conn, Document("dart:20260105000003", "dart", "999999", "엉뚱한회사", "엉뚱한 제목", D2),
                 "20260105000003")
    with pytest.raises(Conflict):
        normalize(conn, raw_dir, "dart")
    assert get_document(conn, "dart:20260102000001") is not None   # 첫날은 들어갔다
    assert get_document(conn, "dart:20260105000002") is None       # 둘째 날은 통째로 취소됐다
    assert get_document(conn, "dart:20260105000004") is None


def test_no_raw_files_is_fine(raw_dir, conn):
    result = normalize(conn, raw_dir, "dart")
    assert result.as_counts() == {
        "raw_records": 0, "raw_keys": 0, "later_versions": 0,
        "documents_new": 0, "documents_existing": 0,
        "excluded_new": 0, "excluded_existing": 0, "excluded_by_reason": {}}


def test_a_converter_passed_in_is_used_instead_of_the_usual_one(raw_dir, conn):
    store(raw_dir, D1, [item(D1, 1), item(D1, 2)])
    result = normalize(conn, raw_dir, "dart", lambda key, payload: Exclusion("custom_rule", key))
    assert (result.documents_new, result.excluded_new) == (0, 2)
    assert excluded_by_reason(conn, "dart") == {"custom_rule": 2}


def test_unknown_source_is_refused(raw_dir, conn):
    with pytest.raises(ValueError):
        normalize(conn, raw_dir, "blog")
