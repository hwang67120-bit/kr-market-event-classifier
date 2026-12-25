import sqlite3
from dataclasses import replace
from datetime import date, time

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.store.db import (
    _TABLES_BY_VERSION,
    SCHEMA_VERSION,
    Conflict,
    SchemaMismatch,
    add_document,
    add_excluded,
    connect,
    count_documents,
    count_excluded,
    document_raw_keys,
    documents_per_day,
    documents_per_stock,
    excluded_raw_keys,
    excluded_by_reason,
    exclusion_reasons,
    get_document,
    iter_documents,
    latest_documents,
    open_for_reading,
    release_excluded,
    transaction,
)

# 아래 값은 모두 시험용으로 지어낸 것이다.
DART = Document("dart:20260102000001", "dart", "000000", "가나다전자",
                "단일판매ㆍ공급계약체결", date(2026, 1, 2))
NEWS = Document(news_doc_id("000001", "https://example.com/a"), "news", "000000", "가나다전자",
                "가나다전자, 대규모 공급계약 체결", date(2026, 1, 3), time(9, 30))


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "data" / "kmec.db")
    yield connection
    connection.close()


def table_names(connection):
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row[0] for row in rows} - {"sqlite_sequence"}


# ── 열기 ──────────────────────────────────────────────────────────────────────

def test_connect_creates_the_folder_file_and_tables(tmp_path):
    connection = connect(tmp_path / "new" / "kmec.db")
    assert (tmp_path / "new" / "kmec.db").is_file()
    assert table_names(connection) == {"document", "excluded", "label", "prediction", "run", "theme_label",
                                       "theme_confirmation", "news_tagging", "news_tag"}
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    connection.close()


def test_reopening_keeps_the_data(tmp_path):
    first = connect(tmp_path / "kmec.db")
    add_document(first, DART, "20260102000001")
    first.close()
    second = connect(tmp_path / "kmec.db")
    assert get_document(second, DART.doc_id) == DART
    second.close()


def test_a_file_from_another_schema_version_is_refused(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()
    with pytest.raises(SchemaMismatch):
        connect(tmp_path / "kmec.db")


def test_an_unrelated_database_file_is_refused(tmp_path):
    other = sqlite3.connect(tmp_path / "other.db")
    other.execute("CREATE TABLE something (x)")
    other.commit()
    other.close()
    with pytest.raises(SchemaMismatch):
        connect(tmp_path / "other.db")


# ── 옛 판의 파일 ──────────────────────────────────────────────────────────────

def make_file_of_version(path, version: int) -> None:
    """그 판까지의 표만 있는 DB 파일을 만든다. 옛 코드가 만들어 둔 파일을 흉내 낸다."""
    old = sqlite3.connect(path)
    old.executescript("".join(_TABLES_BY_VERSION[:version]) + f"PRAGMA user_version = {version};")
    old.close()


def table_definitions(connection) -> set[str]:
    return {row[0] for row in connection.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}


def test_the_table_set_is_at_its_fourth_version():
    assert SCHEMA_VERSION == 4      # 판을 올리면 문서(docs/design.md 4번)도 함께 고친다


def test_a_file_of_the_first_version_gets_the_new_table_and_keeps_its_data(tmp_path):
    make_file_of_version(tmp_path / "kmec.db", 1)
    old = sqlite3.connect(tmp_path / "kmec.db")
    assert "theme_label" not in table_names(old)
    old.execute("INSERT INTO document VALUES (?, 'dart', '20260102000001', '000000', '가나다전자', ?, '2026-01-02', NULL)",
                (DART.doc_id, DART.title))
    old.commit()
    old.close()

    connection = connect(tmp_path / "kmec.db")
    assert "theme_label" in table_names(connection)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert get_document(connection, DART.doc_id) == DART           # 있던 자료는 그대로다
    connection.close()


def test_a_file_of_the_second_version_gets_the_confirmation_table_and_keeps_its_theme_labels(tmp_path):
    make_file_of_version(tmp_path / "kmec.db", 2)
    old = sqlite3.connect(tmp_path / "kmec.db")
    assert "theme_confirmation" not in table_names(old)
    old.execute("INSERT INTO document VALUES (?, 'dart', '20260102000001', '000000', '가나다전자', ?, '2026-01-02', NULL)",
                (DART.doc_id, DART.title))
    old.execute("INSERT INTO theme_label VALUES"
                " (?, 'aaaaaaaaaaaa', 'llm:fake-model-1b:p1', '햇빛', NULL, '2026-01-02T00:00:00Z')",
                (DART.doc_id,))
    old.commit()
    old.close()

    connection = connect(tmp_path / "kmec.db")
    assert "theme_confirmation" in table_names(connection)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert connection.execute("SELECT bucket FROM theme_label").fetchone()[0] == "햇빛"   # 있던 테마 라벨은 그대로다
    assert connection.execute("SELECT count(*) FROM theme_confirmation").fetchone()[0] == 0
    connection.close()


def test_a_file_of_the_third_version_gets_the_news_tag_tables_and_keeps_its_confirmations(tmp_path):
    make_file_of_version(tmp_path / "kmec.db", 3)
    old = sqlite3.connect(tmp_path / "kmec.db")
    assert not {"news_tagging", "news_tag"} & table_names(old)
    old.execute("INSERT INTO document VALUES (?, 'dart', '20260102000001', '000000', '가나다전자', ?, '2026-01-02', NULL)",
                (DART.doc_id, DART.title))
    old.execute("INSERT INTO theme_label VALUES"
                " (?, 'aaaaaaaaaaaa', 'llm:fake-model-1b:p1', '햇빛', NULL, '2026-01-02T00:00:00Z')", (DART.doc_id,))
    old.commit()
    old.close()

    connection = connect(tmp_path / "kmec.db")
    assert {"news_tagging", "news_tag"} <= table_names(connection)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert connection.execute("SELECT bucket FROM theme_label").fetchone()[0] == "햇빛"   # 있던 것은 그대로다
    assert connection.execute("SELECT count(*) FROM news_tagging").fetchone()[0] == 0
    connection.close()


@pytest.mark.parametrize("version", [1, 2, 3])
def test_a_raised_file_has_the_same_tables_as_a_new_one(tmp_path, version):
    make_file_of_version(tmp_path / "old.db", version)
    raised, new = connect(tmp_path / "old.db"), connect(tmp_path / "new.db")
    assert table_definitions(raised) == table_definitions(new)
    raised.close()
    new.close()


def test_opening_a_file_of_the_current_version_changes_nothing(tmp_path):
    connect(tmp_path / "kmec.db").close()
    before = (tmp_path / "kmec.db").read_bytes()
    connect(tmp_path / "kmec.db").close()
    assert (tmp_path / "kmec.db").read_bytes() == before


# ── 문서 ──────────────────────────────────────────────────────────────────────

def test_documents_round_trip_with_and_without_time(conn):
    assert add_document(conn, DART, "20260102000001") is True
    assert add_document(conn, NEWS, "https://example.com/a") is True
    assert get_document(conn, DART.doc_id) == DART
    assert get_document(conn, NEWS.doc_id) == NEWS
    assert get_document(conn, "dart:99999999999999") is None


def test_the_same_document_twice_is_stored_once(conn):
    add_document(conn, DART, "20260102000001")
    assert add_document(conn, DART, "20260102000001") is False
    assert count_documents(conn, "dart") == 1


def test_a_stored_document_is_not_overwritten(conn):
    add_document(conn, DART, "20260102000001")
    with pytest.raises(Conflict):
        add_document(conn, replace(DART, title="바뀐 제목"), "20260102000001")
    with pytest.raises(Conflict):
        add_document(conn, DART, "다른 원본 키")
    assert get_document(conn, DART.doc_id) == DART


def test_one_raw_record_cannot_become_two_documents(conn):
    add_document(conn, DART, "20260102000001")
    with pytest.raises(Conflict):
        add_document(conn, replace(DART, doc_id="dart:20260102000002"), "20260102000001")
    assert count_documents(conn, "dart") == 1


def test_iter_documents_filters_and_orders(conn):
    older = replace(DART, doc_id="dart:20251231000009", pub_date=date(2025, 12, 31))
    add_document(conn, NEWS, "https://example.com/a")
    add_document(conn, DART, "20260102000001")
    add_document(conn, older, "20251231000009")
    assert list(iter_documents(conn)) == [older, DART, NEWS]
    assert list(iter_documents(conn, source="dart")) == [older, DART]
    assert list(iter_documents(conn, first_day=date(2026, 1, 2))) == [DART, NEWS]
    assert list(iter_documents(conn, last_day=date(2026, 1, 2))) == [older, DART]
    assert list(iter_documents(conn, first_day=date(2026, 1, 2), last_day=date(2026, 1, 2))) == [DART]
    assert list(iter_documents(conn, source="news", last_day=date(2026, 1, 2))) == []


@pytest.mark.parametrize("raw_key", ["", "  ", None])
def test_document_needs_a_raw_key(conn, raw_key):
    with pytest.raises(ValueError):
        add_document(conn, DART, raw_key)


# ── 뺀 원본 ───────────────────────────────────────────────────────────────────

def test_excluded_records_keep_their_reason(conn):
    assert add_excluded(conn, "news", "https://example.com/b", "duplicate_title", NEWS.doc_id) is True
    assert add_excluded(conn, "news", "https://example.com/c", "empty_title") is True
    assert add_excluded(conn, "news", "https://example.com/d", "duplicate_title", NEWS.doc_id) is True
    assert count_excluded(conn, "news") == 3
    assert count_excluded(conn, "dart") == 0
    assert excluded_by_reason(conn, "news") == {"duplicate_title": 2, "empty_title": 1}
    assert exclusion_reasons(conn, "news") == {
        "https://example.com/b": "duplicate_title", "https://example.com/c": "empty_title",
        "https://example.com/d": "duplicate_title"}
    assert exclusion_reasons(conn, "dart") == {}


def test_release_excluded_removes_only_records_of_retired_reasons(conn):
    add_excluded(conn, "news", "k1", "no_company_name")
    add_excluded(conn, "news", "k2", "empty_title")
    add_excluded(conn, "dart", "k1", "no_company_name")
    retired = frozenset({"no_company_name"})
    assert release_excluded(conn, "news", "k1", retired) is True
    assert release_excluded(conn, "news", "k1", retired) is False      # 이미 지운 것
    assert release_excluded(conn, "news", "k2", retired) is False      # 다른 사유로 뺀 것은 건드리지 않는다
    assert release_excluded(conn, "news", "k9", retired) is False      # 뺀 적이 없는 것
    assert excluded_by_reason(conn, "news") == {"empty_title": 1}
    assert count_excluded(conn, "dart") == 1                           # 다른 출처의 같은 키는 그대로다


def test_a_released_record_can_become_a_document(conn):
    add_excluded(conn, "news", "https://example.com/a", "no_company_name")
    with pytest.raises(Conflict):
        add_document(conn, NEWS, "https://example.com/a")              # 풀어 주기 전에는 문서가 될 수 없다
    release_excluded(conn, "news", "https://example.com/a", frozenset({"no_company_name"}))
    assert add_document(conn, NEWS, "https://example.com/a") is True


def test_the_same_exclusion_twice_is_stored_once(conn):
    add_excluded(conn, "news", "https://example.com/b", "empty_title")
    assert add_excluded(conn, "news", "https://example.com/b", "empty_title") is False
    assert count_excluded(conn, "news") == 1


def test_an_exclusion_is_not_overwritten_with_another_reason(conn):
    add_excluded(conn, "news", "https://example.com/b", "empty_title")
    with pytest.raises(Conflict):
        add_excluded(conn, "news", "https://example.com/b", "duplicate_title")
    assert excluded_by_reason(conn, "news") == {"empty_title": 1}


def test_a_raw_record_is_either_a_document_or_excluded_never_both(conn):
    """원본 건수 = 문서 건수 + 뺀 건수가 되려면 한 원본이 양쪽에 들어가면 안 된다."""
    add_document(conn, DART, "20260102000001")
    with pytest.raises(Conflict):
        add_excluded(conn, "dart", "20260102000001", "empty_title")
    add_excluded(conn, "news", "https://example.com/a", "empty_title")
    with pytest.raises(Conflict):
        add_document(conn, NEWS, "https://example.com/a")
    assert (count_documents(conn, "dart"), count_excluded(conn, "dart")) == (1, 0)
    assert (count_documents(conn, "news"), count_excluded(conn, "news")) == (0, 1)


def test_the_same_key_in_different_sources_is_unrelated(conn):
    add_document(conn, DART, "같은 키")
    assert add_excluded(conn, "news", "같은 키", "empty_title") is True


@pytest.mark.parametrize("reason", ["", "Empty", "빈 제목", "empty title", None])
def test_reason_must_be_a_short_code(conn, reason):
    with pytest.raises(ValueError):
        add_excluded(conn, "news", "https://example.com/b", reason)


def test_unknown_source_is_refused(conn):
    with pytest.raises(ValueError):
        add_excluded(conn, "blog", "x", "empty_title")
    with pytest.raises(ValueError):
        add_excluded(conn, "news", "", "empty_title")


# ── 묶음 ──────────────────────────────────────────────────────────────────────

def test_a_failed_batch_leaves_nothing_behind(conn):
    with pytest.raises(Conflict):
        with transaction(conn):
            add_document(conn, DART, "20260102000001")
            add_excluded(conn, "news", "https://example.com/b", "empty_title")
            add_excluded(conn, "dart", "20260102000001", "empty_title")  # 여기서 어긋남
    assert count_documents(conn, "dart") == 0
    assert count_excluded(conn, "news") == 0


def test_a_finished_batch_is_visible_from_another_connection(tmp_path):
    first = connect(tmp_path / "kmec.db")
    with transaction(first):
        add_document(first, DART, "20260102000001")
        add_document(first, NEWS, "https://example.com/a")
    second = connect(tmp_path / "kmec.db")
    assert count_documents(second, "dart") + count_documents(second, "news") == 2
    first.close()
    second.close()


def test_a_single_statement_is_saved_without_a_batch(tmp_path):
    first = connect(tmp_path / "kmec.db")
    add_document(first, DART, "20260102000001")
    second = connect(tmp_path / "kmec.db")
    assert count_documents(second, "dart") == 1
    first.close()
    second.close()


# ── 표의 제약 ─────────────────────────────────────────────────────────────────

def test_labels_and_predictions_need_an_existing_document(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO label VALUES ('dart:00000000000000', 'rule:v1', 'other', 1, "
                     "NULL, NULL, '2026-01-03T00:00:00+00:00')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO prediction VALUES ('dart:00000000000000', 'baseline', 'other', 1, "
                     "0.5, NULL, '2026-01-03T00:00:00+00:00')")


def test_one_labeler_gives_one_label_per_document(conn):
    add_document(conn, DART, "20260102000001")
    insert = ("INSERT INTO label VALUES (?, ?, 'contract', 1, NULL, NULL, '2026-01-03T00:00:00+00:00')")
    conn.execute(insert, (DART.doc_id, "rule:v1"))
    conn.execute(insert, (DART.doc_id, "llm:model-a:p1"))  # 다른 라벨러는 따로 남는다
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(insert, (DART.doc_id, "rule:v1"))


def test_columns_refuse_the_wrong_type(conn):
    add_document(conn, DART, "20260102000001")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO label VALUES (?, 'rule:v1', 'contract', '일', NULL, NULL, 'x')",
                     (DART.doc_id,))


# ── 세기 ──────────────────────────────────────────────────────────────────────

def test_raw_keys_of_documents_and_exclusions(conn):
    add_document(conn, DART, "20260102000001")
    add_document(conn, NEWS, "https://example.com/a")
    add_excluded(conn, "dart", "20260102000002", "no_stock_code")
    assert document_raw_keys(conn, "dart") == {"20260102000001"}
    assert document_raw_keys(conn, "news") == {"https://example.com/a"}
    assert excluded_raw_keys(conn, "dart") == {"20260102000002"}
    assert excluded_raw_keys(conn, "news") == set()


def test_documents_per_day(conn):
    add_document(conn, DART, "20260102000001")
    add_document(conn, replace(DART, doc_id="dart:20260102000002"), "20260102000002")
    add_document(conn, replace(DART, doc_id="dart:20260105000001", pub_date=date(2026, 1, 5)),
                 "20260105000001")
    add_document(conn, NEWS, "https://example.com/a")
    assert documents_per_day(conn, "dart") == {"2026-01-02": 2, "2026-01-05": 1}
    assert documents_per_day(conn, "news") == {"2026-01-03": 1}


def test_documents_per_stock_counts_and_uses_the_latest_name(conn):
    def doc(number, stock_code, corp_name, day):
        return replace(DART, doc_id=f"dart:202601{day:02d}{number:06d}", stock_code=stock_code,
                       corp_name=corp_name, pub_date=date(2026, 1, day))

    add_document(conn, doc(1, "000001", "옛이름", 2), "k1")
    add_document(conn, doc(2, "000001", "새이름", 9), "k2")      # 회사 이름이 바뀜
    add_document(conn, doc(3, "000001", "옛이름", 5), "k3")
    add_document(conn, doc(4, "000002", "둘째회사", 3), "k4")
    assert documents_per_stock(conn, "dart") == [
        ("000001", "새이름", 3), ("000002", "둘째회사", 1)]
    # 고른 종목만. 문서가 없는 종목도 0건으로 보여 준다.
    assert documents_per_stock(conn, "dart", ["000002", "000009"]) == [
        ("000002", "둘째회사", 1), ("000009", "", 0)]
    assert documents_per_stock(conn, "news") == []


# ── 종목으로 좁혀 세기, 최근 것부터 읽기 ──────────────────────────────────────

def stock_news(stock_code: str, number: int, day: int, at: time | None = None) -> Document:
    return Document(news_doc_id(stock_code, f"https://example.com/{number}"), "news", stock_code,
                    f"회사{stock_code}", f"제목 {number}", date(2026, 1, day), at)


def test_documents_are_counted_for_the_named_stocks_only(conn):
    for document in (stock_news("000001", 1, 2), stock_news("000001", 2, 3), stock_news("000002", 3, 2),
                     stock_news("000003", 4, 2), replace(DART, stock_code="000001")):
        add_document(conn, document, raw_key=document.doc_id)
    assert count_documents(conn, "news") == 4
    assert count_documents(conn, "news", ()) == 4                       # 종목을 적지 않으면 좁히지 않는다
    assert count_documents(conn, "news", ("000001",)) == 2              # 그 종목의 공시는 세지 않는다
    assert count_documents(conn, "news", ("000001", "000003")) == 3
    assert count_documents(conn, "news", ("999999",)) == 0
    assert count_documents(conn, "dart", ("000001",)) == 1


def test_latest_documents_come_newest_first_up_to_the_limit(conn):
    oldest = stock_news("000001", 1, 2, time(9, 0))
    same_day_later = stock_news("000001", 2, 3, time(15, 0))
    same_day_earlier = stock_news("000002", 3, 3, time(8, 0))
    for document in (oldest, same_day_later, same_day_earlier, DART):
        add_document(conn, document, raw_key=document.doc_id)
    assert latest_documents(conn, "news", 10) == [same_day_later, same_day_earlier, oldest]
    assert latest_documents(conn, "news", 2) == [same_day_later, same_day_earlier]
    assert latest_documents(conn, "dart", 10) == [DART]


def test_latest_documents_of_the_named_stocks_only(conn):
    first, second, third = stock_news("000001", 1, 2), stock_news("000002", 2, 3), stock_news("000003", 3, 4)
    for document in (first, second, third, replace(DART, stock_code="000001")):
        add_document(conn, document, raw_key=document.doc_id)
    assert latest_documents(conn, "news", 10, ("000001",)) == [first]
    assert latest_documents(conn, "news", 10, ("000003", "000001")) == [third, first]
    assert latest_documents(conn, "news", 1, ("000003", "000001")) == [third]
    assert latest_documents(conn, "news", 10, ("999999",)) == []


# ── 원문 주소: 저장된 문서를 읽을 때 원본 키로 만들어 붙인다 ─────────────────────

VIEWER = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo="


def article(stock_code: str, link: str, day: int = 3) -> Document:
    return Document(news_doc_id(stock_code, link), "news", stock_code, "가나다전자",
                    "가나다전자, 대규모 공급계약 체결", date(2026, 1, day), time(9, 30))


def test_a_filing_read_from_the_store_carries_its_viewer_address(conn):
    add_document(conn, DART, "20260102000001")
    assert DART.source_url is None                                   # 넣기 전의 문서에는 없다
    assert get_document(conn, DART.doc_id).source_url == VIEWER + "20260102000001"
    assert [document.source_url for document in iter_documents(conn, "dart")] == [VIEWER + "20260102000001"]
    assert [document.source_url for document in latest_documents(conn, "dart", 10)] == [VIEWER + "20260102000001"]


def test_an_article_read_from_the_store_carries_the_address_it_was_received_with(conn):
    link = "http://news.example.com/article/1?sid=101&mode=LSD"
    stored = article("000001", link)
    add_document(conn, stored, f"000001:{link}")
    assert get_document(conn, stored.doc_id).source_url == link
    assert [document.source_url for document in iter_documents(conn, "news")] == [link]
    assert [document.source_url for document in latest_documents(conn, "news", 10)] == [link]


@pytest.mark.parametrize("link", [
    "javascript:alert(1)",
    "javascript://news.example.com/%0aalert(1)",
    'https://news.example.com/a"onmouseover="x',
    "https://news.example.com@other.example.org/a",
])
def test_an_article_stored_with_an_unsafe_address_is_read_without_an_address(conn, link):
    stored = article("000001", link)
    add_document(conn, stored, f"000001:{link}")
    read = get_document(conn, stored.doc_id)
    assert read == stored                 # 문서는 그대로 읽힌다. 제목과 날짜는 쓸 수 있다
    assert read.source_url is None        # 링크만 없다


def test_a_document_whose_raw_key_has_another_shape_is_read_without_an_address(conn):
    add_document(conn, DART, "접수번호가 아닌 키")
    add_document(conn, NEWS, "https://example.com/a")        # 종목 코드가 앞에 없는 키
    assert get_document(conn, DART.doc_id).source_url is None
    assert get_document(conn, NEWS.doc_id).source_url is None


def test_each_document_gets_its_own_address(conn):
    second_filing = replace(DART, doc_id="dart:20260102000002")
    first_link, second_link = "https://news.example.com/1", "https://other.example.org/2"
    first_article, second_article = article("000001", first_link), article("000002", second_link, day=4)
    add_document(conn, DART, "20260102000001")
    add_document(conn, second_filing, "20260102000002")
    add_document(conn, first_article, f"000001:{first_link}")
    add_document(conn, second_article, f"000002:{second_link}")
    assert {document.doc_id: document.source_url for document in iter_documents(conn)} == {
        DART.doc_id: VIEWER + "20260102000001",
        second_filing.doc_id: VIEWER + "20260102000002",
        first_article.doc_id: first_link,
        second_article.doc_id: second_link,
    }


# ── 읽기만 하려고 열기 ────────────────────────────────────────────────────────

def file_bytes(path) -> bytes:
    return path.read_bytes()


def test_open_for_reading_reads_what_was_stored(tmp_path):
    writer = connect(tmp_path / "kmec.db")
    add_document(writer, DART, "20260102000001")
    writer.close()
    reader = open_for_reading(tmp_path / "kmec.db")
    assert get_document(reader, DART.doc_id) == DART
    reader.close()


def test_open_for_reading_does_not_make_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_for_reading(tmp_path / "없는 폴더" / "kmec.db")
    assert list(tmp_path.iterdir()) == []


def test_open_for_reading_refuses_to_write(tmp_path):
    connect(tmp_path / "kmec.db").close()
    reader = open_for_reading(tmp_path / "kmec.db")
    with pytest.raises(sqlite3.OperationalError):
        add_document(reader, DART, "20260102000001")
    reader.close()


@pytest.mark.parametrize("version", range(1, SCHEMA_VERSION))
def test_open_for_reading_leaves_an_older_file_at_its_version(tmp_path, version):
    """connect는 옛 판의 파일을 새 판으로 올린다. 읽기만 하려고 열 때는 올리지 않는다."""
    path = tmp_path / "kmec.db"
    make_file_of_version(path, version)
    before = file_bytes(path)
    reader = open_for_reading(path)
    assert reader.execute("PRAGMA user_version").fetchone()[0] == version
    assert list(iter_documents(reader)) == []
    reader.close()
    assert file_bytes(path) == before


def test_open_for_reading_opens_a_file_of_the_current_version(tmp_path):
    connect(tmp_path / "kmec.db").close()
    reader = open_for_reading(tmp_path / "kmec.db")
    assert reader.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    reader.close()


@pytest.mark.parametrize("version", [0, SCHEMA_VERSION + 1])
def test_open_for_reading_refuses_an_empty_or_newer_file(tmp_path, version):
    path = tmp_path / "kmec.db"
    other = sqlite3.connect(path)
    other.execute("CREATE TABLE something (x)")
    other.execute(f"PRAGMA user_version = {version}")
    other.close()
    with pytest.raises(SchemaMismatch):
        open_for_reading(path)


def test_open_for_reading_works_in_a_folder_with_spaces_and_korean(tmp_path):
    folder = tmp_path / "자료 폴더 100%"
    connect(folder / "kmec.db").close()
    open_for_reading(folder / "kmec.db").close()


def test_open_for_reading_gives_rows_by_column_name(tmp_path):
    writer = connect(tmp_path / "kmec.db")
    add_document(writer, DART, "20260102000001")
    writer.close()
    reader = open_for_reading(tmp_path / "kmec.db")
    assert reader.execute("SELECT * FROM document").fetchone()["title"] == DART.title
    reader.close()
