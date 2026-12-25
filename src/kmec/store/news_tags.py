"""뉴스 태그를 넣고 읽는 곳 (docs/design.md 23번).

뉴스 태그: 뉴스 제목이 다루는 산업과 주제에 붙인 이름표 (kmec.domain.tags).
태그를 붙인 쪽의 이름(tagger)에는 모델, 프롬프트 판, 방식, 태그 묶음의 지문이 들어 있다.

지키는 것:
- 한 문서에, 태그를 붙인 것 하나는 태그를 한 번만 붙인다. 붙인 태그는 0개일 수도, 여러 개일 수도 있다.
- 이미 붙인 것은 다른 태그로 덮어쓰지 않는다. 조건이 바뀌면 다른 tagger 로 새로 붙인다.
"""
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

from kmec.domain.document import Document
from kmec.domain.tags import Tag
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, document_from_row, transaction

_NOT_TAGGED_YET = (" FROM document WHERE source = ? AND NOT EXISTS (SELECT 1 FROM news_tagging"
                   " WHERE news_tagging.doc_id = document.doc_id AND news_tagging.tagger = ?)")


@dataclass(frozen=True, slots=True)
class StoredTags:
    """문서 하나에 붙여 둔 태그."""
    tags: frozenset[Tag]
    unread_answers: int   # 붙일 때 모델의 답을 읽지 못한 횟수


def get_news_tags(conn: sqlite3.Connection, doc_id: str, tagger: str) -> StoredTags | None:
    """그 문서에 붙여 둔 태그. 아직 붙여 보지 않았으면 None, 붙여 보았는데 맞는 태그가 없었으면 빈 묶음."""
    tagging = conn.execute("SELECT unread_answers FROM news_tagging WHERE doc_id = ? AND tagger = ?",
                           (doc_id, tagger)).fetchone()
    if tagging is None:
        return None
    rows = conn.execute("SELECT upper, detail FROM news_tag WHERE doc_id = ? AND tagger = ?", (doc_id, tagger))
    return StoredTags(frozenset(Tag(row["upper"], row["detail"]) for row in rows), tagging["unread_answers"])


def add_news_tags(conn: sqlite3.Connection, doc_id: str, tagger: str, stored: StoredTags,
                  created_at: datetime, run_id: int | None = None) -> bool:
    """문서 하나에 붙인 태그를 넣는다. 똑같은 것이 이미 있으면 False, 새로 넣었으면 True.

    같은 문서에 같은 tagger 로 다른 태그를 붙이려 하면 Conflict.
    """
    existing = get_news_tags(conn, doc_id, tagger)
    if existing is not None:
        if existing.tags == stored.tags:
            return False
        raise Conflict(f"{tagger}가 {doc_id}에 이미 다른 태그를 붙였습니다 "
                       f"(있던 것: {sorted(map(str, existing.tags))}, 넣으려는 것: {sorted(map(str, stored.tags))})")
    try:
        with transaction(conn):
            conn.execute("INSERT INTO news_tagging (doc_id, tagger, unread_answers, run_id, created_at)"
                         " VALUES (?, ?, ?, ?, ?)",
                         (doc_id, tagger, stored.unread_answers, run_id, utc_stamp(created_at)))
            conn.executemany("INSERT INTO news_tag (doc_id, tagger, upper, detail) VALUES (?, ?, ?, ?)",
                             [(doc_id, tagger, tag.upper, tag.detail) for tag in sorted(stored.tags)])
    except sqlite3.IntegrityError as error:
        raise ValueError(f"뉴스 태그를 넣을 수 없습니다 (없는 문서이거나 없는 실행): {error}") from error
    return True


def tags_of_same_title(conn: sqlite3.Connection, title: str, source: str, tagger: str) -> StoredTags | None:
    """제목이 같은 다른 문서에 이미 붙여 둔 태그. 같은 제목을 두 번 묻지 않으려고 쓴다. 없으면 None."""
    row = conn.execute(
        "SELECT document.doc_id FROM document JOIN news_tagging USING (doc_id)"
        " WHERE document.title = ? AND document.source = ? AND news_tagging.tagger = ?"
        " ORDER BY document.doc_id LIMIT 1", (title, source, tagger)).fetchone()
    return get_news_tags(conn, row["doc_id"], tagger) if row is not None else None


def documents_not_tagged(conn: sqlite3.Connection, source: str, tagger: str,
                         limit: int | None = None) -> list[Document]:
    """그 출처의 문서 가운데 이 tagger 가 아직 태그를 붙여 보지 않은 것을 날짜순으로 돌려준다."""
    rows = conn.execute("SELECT *" + _NOT_TAGGED_YET + " ORDER BY pub_date, doc_id LIMIT ?",
                        (source, tagger, -1 if limit is None else limit))   # SQLite에서 LIMIT -1은 '끝까지'다
    return [document_from_row(row) for row in rows]


def count_documents_not_tagged(conn: sqlite3.Connection, source: str, tagger: str) -> int:
    return conn.execute("SELECT count(*)" + _NOT_TAGGED_YET, (source, tagger)).fetchone()[0]


def count_documents_by_tag(conn: sqlite3.Connection, source: str, tagger: str) -> dict[Tag, int]:
    """태그 → 그 태그가 붙은 그 출처의 문서 수. 한 건도 붙지 않은 태그는 빠진다."""
    rows = conn.execute(
        "SELECT news_tag.upper, news_tag.detail, count(*) AS documents FROM news_tag JOIN document USING (doc_id)"
        " WHERE news_tag.tagger = ? AND document.source = ? GROUP BY news_tag.upper, news_tag.detail"
        " ORDER BY news_tag.upper, news_tag.detail", (tagger, source))
    return {Tag(row["upper"], row["detail"]): row["documents"] for row in rows}


def tags_by_document(conn: sqlite3.Connection, source: str, tagger: str) -> dict[str, frozenset[Tag]]:
    """문서 번호 → 붙은 태그. 이 tagger 가 태그를 붙여 본 그 출처의 문서만 들어 있다. 붙여 봤는데 0개면 빈 묶음이다.

    태그 표가 생기기 전의 옛 판 파일(읽기 전용으로 열면 옛 판 그대로다)에서는 붙여 본 문서가 없으므로 빈 dict.
    """
    has_tables = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'news_tagging'").fetchone()
    if has_tables is None:
        return {}
    return {document.doc_id: tags for document, tags in iter_tagged_documents(conn, source, tagger)}


def iter_tagged_documents(conn: sqlite3.Connection, source: str,
                          tagger: str) -> Iterator[tuple[Document, frozenset[Tag]]]:
    """이 tagger 가 태그를 붙여 본 그 출처의 문서와 붙은 태그를, 새 것부터 돌려준다. 태그가 0개인 문서도 나온다."""
    tags_by_doc: dict[str, set[Tag]] = {}
    for row in conn.execute("SELECT doc_id, upper, detail FROM news_tag WHERE tagger = ?", (tagger,)):
        tags_by_doc.setdefault(row["doc_id"], set()).add(Tag(row["upper"], row["detail"]))
    rows = conn.execute(
        "SELECT document.* FROM document JOIN news_tagging USING (doc_id)"
        " WHERE document.source = ? AND news_tagging.tagger = ?"
        " ORDER BY document.pub_date DESC, document.pub_time DESC, document.doc_id", (source, tagger))
    for row in rows:
        yield document_from_row(row), frozenset(tags_by_doc.get(row["doc_id"], ()))
