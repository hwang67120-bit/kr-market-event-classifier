from datetime import date, datetime, timedelta, timezone

import pytest

from fake_dart import item
from kmec.collect.checks import CountMismatch, raw_summary, verify_counts
from kmec.collect.normalize import normalize
from kmec.domain.document import Document
from kmec.store.db import add_document, add_excluded, connect
from kmec.store.raw_files import append_raw

D1, D2 = date(2026, 1, 2), date(2026, 1, 5)
T1 = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)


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


@pytest.fixture
def filled(raw_dir, conn):
    """원본 5건(문서 3, 뺀 것 2)을 넣고 정제까지 마친 상태."""
    store(raw_dir, D1, [item(D1, 1), item(D1, 2), {**item(D1, 3), "stock_code": ""}])
    store(raw_dir, D2, [item(D2, 4), {**item(D2, 5), "report_nm": " "}])
    normalize(conn, raw_dir, "dart")
    return raw_dir, conn


# ── 원본 세기 ─────────────────────────────────────────────────────────────────

def test_raw_summary_counts(raw_dir):
    first = item(D1, 1)
    store(raw_dir, D1, [first, item(D1, 2), {**item(D1, 3), "stock_code": ""}])
    store(raw_dir, D1, [{**first, "rm": "정"}], T1 + timedelta(days=1))   # 같은 키가 다시 옴
    # 빈 칸이 있는 건이 다시 와도 빈 칸은 한 번만 센다
    store(raw_dir, D1, [{**item(D1, 3), "stock_code": "", "rm": "정"}], T1 + timedelta(days=1))
    store(raw_dir, D2, [{**item(D2, 4), "report_nm": "  "}, {**item(D2, 5), "corp_name": None}])
    summary = raw_summary(raw_dir, "dart", ("stock_code", "corp_name", "report_nm"))
    assert summary == {
        "records": 7, "keys": 5, "later_versions": 2,
        "days": 2, "first_day": "2026-01-02", "last_day": "2026-01-05",
        "per_day": {"2026-01-02": 3, "2026-01-05": 2},
        "blank": {"stock_code": 1, "corp_name": 1, "report_nm": 1},
    }


def test_raw_summary_of_nothing(raw_dir):
    assert raw_summary(raw_dir, "dart", ("stock_code",)) == {
        "records": 0, "keys": 0, "later_versions": 0, "days": 0,
        "first_day": None, "last_day": None, "per_day": {}, "blank": {"stock_code": 0}}


# ── 원본 = 문서 + 뺀 것 ───────────────────────────────────────────────────────

def test_counts_match_after_normalizing(filled):
    raw_dir, conn = filled
    assert verify_counts(conn, raw_dir, "dart") == {
        "raw_keys": 5, "documents": 3, "excluded": 2,
        "excluded_by_reason": {"empty_title": 1, "no_stock_code": 1}}


def test_empty_is_consistent(raw_dir, conn):
    assert verify_counts(conn, raw_dir, "dart")["raw_keys"] == 0


def test_raw_not_yet_normalized_is_a_mismatch(filled):
    raw_dir, conn = filled
    store(raw_dir, D2, [item(D2, 6)])          # 받기만 하고 정제를 안 돌림
    with pytest.raises(CountMismatch, match="문서에도 뺀 목록에도 없는 것 1건"):
        verify_counts(conn, raw_dir, "dart")


def test_a_document_that_vanished_is_a_mismatch(filled):
    raw_dir, conn = filled
    conn.execute("DELETE FROM document WHERE doc_id = 'dart:20260102000001'")
    with pytest.raises(CountMismatch):
        verify_counts(conn, raw_dir, "dart")


def test_a_document_without_a_raw_record_is_a_mismatch(filled):
    raw_dir, conn = filled
    add_document(conn, Document("dart:20260109000099", "dart", "000099", "출처 없는 회사", "제목",
                                date(2026, 1, 9)), "20260109000099")
    with pytest.raises(CountMismatch, match="원본에 없는데 DB에 있는 것 1건"):
        verify_counts(conn, raw_dir, "dart")


def test_one_lost_and_one_stray_is_caught_even_though_totals_match(filled):
    """하나가 사라지고 엉뚱한 하나가 들어오면 건수는 같다. 키를 맞춰 봐야 잡힌다."""
    raw_dir, conn = filled
    conn.execute("DELETE FROM document WHERE doc_id = 'dart:20260102000001'")
    add_excluded(conn, "dart", "20260109000099", "empty_title")
    with pytest.raises(CountMismatch) as caught:
        verify_counts(conn, raw_dir, "dart")
    assert "없는 것 1건" in str(caught.value) and "원본에 없는데" in str(caught.value)


def test_a_key_in_both_tables_is_a_mismatch(filled):
    raw_dir, conn = filled
    # 정상 경로로는 만들 수 없는 상태라 표에 직접 넣는다.
    conn.execute("INSERT INTO excluded VALUES ('dart', '20260102000001', 'empty_title', '')")
    with pytest.raises(CountMismatch, match="양쪽에 있는 것 1건"):
        verify_counts(conn, raw_dir, "dart")


def test_other_sources_do_not_disturb_the_check(filled):
    raw_dir, conn = filled
    add_excluded(conn, "news", "https://example.com/x", "empty_title")
    assert verify_counts(conn, raw_dir, "dart")["raw_keys"] == 5
