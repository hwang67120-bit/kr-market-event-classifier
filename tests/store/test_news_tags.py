"""뉴스 태그 저장. 아래 값은 모두 시험용으로 지어낸 것이다."""
import sqlite3
from datetime import date, datetime, time, timezone

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.tags import Tag
from kmec.store.db import _TABLES_BY_VERSION, SCHEMA_VERSION, Conflict, add_document, connect, open_for_reading
from kmec.store.news_tags import (
    StoredTags,
    add_news_tags,
    count_documents_by_tag,
    count_documents_not_tagged,
    documents_not_tagged,
    get_news_tags,
    iter_tagged_documents,
    tags_by_document,
    tags_of_same_title,
)

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)
TAGGER, OTHER_TAGGER = "llm:fake-model-1b:p1:tag-c:aaaaaaaaaaaa", "llm:fake-model-1b:p1:tag-d:aaaaaaaaaaaa"
ROOF, FIELD, WIND = Tag("빛", "지붕판"), Tag("빛", "들판"), Tag("바람")


def news(number: int, title: str, day: int = 2, at: time | None = None) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001", "가나다",
                    title, date(2026, 1, day), at)


FIRST, SECOND, SAME_TITLE = news(1, "지붕판 공장 준공"), news(2, "과자 출시", day=3), news(3, "지붕판 공장 준공", day=4)


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    for document in (FIRST, SECOND, SAME_TITLE):
        add_document(connection, document, raw_key=document.doc_id)
    yield connection
    connection.close()


def add(conn, document, tags, tagger=TAGGER, unread=0):
    return add_news_tags(conn, document.doc_id, tagger, StoredTags(frozenset(tags), unread), NOW)


def test_several_tags_are_stored_for_one_document(conn):
    assert add(conn, FIRST, {ROOF, WIND}) is True
    assert get_news_tags(conn, FIRST.doc_id, TAGGER) == StoredTags(frozenset({ROOF, WIND}), 0)


def test_no_tag_is_different_from_not_tagged_yet(conn):
    add(conn, SECOND, set(), unread=2)
    assert get_news_tags(conn, SECOND.doc_id, TAGGER) == StoredTags(frozenset(), 2)     # 붙여 보았고 0개였다
    assert get_news_tags(conn, FIRST.doc_id, TAGGER) is None                            # 아직 붙여 보지 않았다


def test_the_same_tags_twice_are_stored_once_and_other_tags_are_refused(conn):
    add(conn, FIRST, {ROOF})
    assert add(conn, FIRST, {ROOF}) is False
    with pytest.raises(Conflict):
        add(conn, FIRST, {ROOF, WIND})
    with pytest.raises(Conflict):
        add(conn, FIRST, set())
    assert get_news_tags(conn, FIRST.doc_id, TAGGER).tags == {ROOF}                     # 덮어쓰지 않았다


def test_each_tagger_keeps_its_own_tags(conn):
    add(conn, FIRST, {ROOF})
    add(conn, FIRST, {FIELD}, tagger=OTHER_TAGGER)
    assert get_news_tags(conn, FIRST.doc_id, TAGGER).tags == {ROOF}
    assert get_news_tags(conn, FIRST.doc_id, OTHER_TAGGER).tags == {FIELD}


def test_tags_for_a_missing_document_are_refused_and_leave_nothing(conn):
    with pytest.raises(ValueError):
        add_news_tags(conn, "news:000001:none", TAGGER, StoredTags(frozenset({ROOF}), 0), NOW)
    assert conn.execute("SELECT count(*) FROM news_tagging").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM news_tag").fetchone()[0] == 0


def test_documents_not_tagged_come_oldest_first(conn):
    assert documents_not_tagged(conn, "news", TAGGER) == [FIRST, SECOND, SAME_TITLE]
    add(conn, SECOND, set())
    assert documents_not_tagged(conn, "news", TAGGER) == [FIRST, SAME_TITLE]
    assert documents_not_tagged(conn, "news", TAGGER, limit=1) == [FIRST]
    assert count_documents_not_tagged(conn, "news", TAGGER) == 2
    assert count_documents_not_tagged(conn, "news", OTHER_TAGGER) == 3
    assert documents_not_tagged(conn, "dart", TAGGER) == []


def test_tags_of_the_same_title_are_found_for_another_document(conn):
    assert tags_of_same_title(conn, FIRST.title, "news", TAGGER) is None
    add(conn, FIRST, {ROOF}, unread=1)
    assert tags_of_same_title(conn, SAME_TITLE.title, "news", TAGGER) == StoredTags(frozenset({ROOF}), 1)
    assert tags_of_same_title(conn, SAME_TITLE.title, "news", OTHER_TAGGER) is None
    assert tags_of_same_title(conn, SECOND.title, "news", TAGGER) is None


def test_documents_are_counted_per_tag(conn):
    add(conn, FIRST, {ROOF, WIND})
    add(conn, SAME_TITLE, {ROOF})
    add(conn, SECOND, set())
    assert count_documents_by_tag(conn, "news", TAGGER) == {WIND: 1, ROOF: 2}
    assert count_documents_by_tag(conn, "news", OTHER_TAGGER) == {}


def test_tagged_documents_come_newest_first_with_their_tags(conn):
    add(conn, FIRST, {ROOF, WIND})
    add(conn, SECOND, set())
    tagged = list(iter_tagged_documents(conn, "news", TAGGER))
    assert tagged == [(SECOND, frozenset()), (FIRST, frozenset({ROOF, WIND}))]
    assert list(iter_tagged_documents(conn, "news", OTHER_TAGGER)) == []


# ── 문서 번호로 읽기 ──────────────────────────────────────────────────────────

def test_tags_by_document_hold_only_documents_that_were_tried(conn):
    add(conn, FIRST, {ROOF, WIND})
    add(conn, SECOND, set())
    assert tags_by_document(conn, "news", TAGGER) == {FIRST.doc_id: frozenset({ROOF, WIND}),
                                                      SECOND.doc_id: frozenset()}      # SAME_TITLE은 붙여 보지 않았다


def test_tags_by_document_take_only_that_tagger_and_source(conn):
    add(conn, FIRST, {ROOF})
    add(conn, FIRST, {FIELD}, tagger=OTHER_TAGGER)
    assert tags_by_document(conn, "news", TAGGER) == {FIRST.doc_id: frozenset({ROOF})}
    assert tags_by_document(conn, "news", OTHER_TAGGER) == {FIRST.doc_id: frozenset({FIELD})}
    assert tags_by_document(conn, "dart", TAGGER) == {}


@pytest.mark.parametrize("version", range(1, SCHEMA_VERSION))
def test_tags_by_document_are_empty_in_a_file_from_before_the_tag_tables(tmp_path, version):
    """읽기 전용으로 연 옛 판의 파일에는 태그 표가 없다. 오류가 아니라 "붙여 본 문서 없음"이다."""
    old = sqlite3.connect(tmp_path / "old.db")
    old.executescript("".join(_TABLES_BY_VERSION[:version]) + f"PRAGMA user_version = {version};")
    old.close()
    reader = open_for_reading(tmp_path / "old.db")
    assert tags_by_document(reader, "news", TAGGER) == {}
    reader.close()


def test_tags_by_document_read_through_a_read_only_connection(tmp_path, conn):
    add(conn, FIRST, {ROOF})
    reader = open_for_reading(tmp_path / "kmec.db")
    assert tags_by_document(reader, "news", TAGGER) == {FIRST.doc_id: frozenset({ROOF})}
    reader.close()
