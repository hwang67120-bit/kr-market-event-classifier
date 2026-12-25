"""라벨을 넣고 세는 곳 (docs/design.md 4번).

지키는 것:
- 한 문서에 한 라벨러는 라벨을 하나만 붙인다.
- 이미 붙은 라벨은 다른 내용으로 덮어쓰지 않는다. 조건이 바뀌었으면 라벨러 이름을 바꿔 새로 붙인다.
"""
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from kmec.domain.document import Document
from kmec.domain.label import Label
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, document_from_row


@dataclass(frozen=True, slots=True)
class LabeledDocument:
    """문서 한 건과, 한 라벨러가 거기에 붙인 라벨."""
    document: Document
    label: Label


def _to_label(row: sqlite3.Row) -> Label:
    return Label(row["doc_id"], row["labeler"], row["category"], row["category_version"],
                 row["evidence"])


def get_label(conn: sqlite3.Connection, doc_id: str, labeler: str) -> Label | None:
    row = conn.execute("SELECT * FROM label WHERE doc_id = ? AND labeler = ?",
                       (doc_id, labeler)).fetchone()
    return _to_label(row) if row is not None else None


def add_label(conn: sqlite3.Connection, label: Label, created_at: datetime,
              run_id: int | None = None) -> bool:
    """라벨을 넣는다. 똑같은 라벨이 이미 있으면 False, 새로 넣었으면 True.

    같은 문서에 같은 라벨러가 다른 내용을 붙이려 하면 Conflict.
    """
    existing = get_label(conn, label.doc_id, label.labeler)
    if existing is not None:
        if existing == label:
            return False
        raise Conflict(
            f"{label.labeler}가 {label.doc_id}에 이미 다른 라벨을 붙였습니다 "
            f"(있던 것: {existing.category}, 넣으려는 것: {label.category})"
        )
    try:
        conn.execute(
            "INSERT INTO label (doc_id, labeler, category, category_version, evidence, run_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (label.doc_id, label.labeler, label.category, label.category_version, label.evidence,
             run_id, utc_stamp(created_at)),
        )
    except sqlite3.IntegrityError as error:
        raise ValueError(f"라벨을 넣을 수 없습니다 (없는 문서이거나 없는 실행): {error}") from error
    return True


def count_labels(conn: sqlite3.Connection, labeler: str) -> int:
    return conn.execute("SELECT count(*) FROM label WHERE labeler = ?", (labeler,)).fetchone()[0]


def count_labels_by_category(conn: sqlite3.Connection, labeler: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT category, count(*) FROM label WHERE labeler = ? GROUP BY category ORDER BY category",
        (labeler,),
    )
    return {category: count for category, count in rows}


def most_common_titles(conn: sqlite3.Connection, labeler: str, category: str,
                       limit: int) -> list[tuple[str, int]]:
    """그 라벨러가 그 범주를 붙인 문서들의 제목을 많은 순으로 돌려준다: (제목, 건수)."""
    rows = conn.execute(
        "SELECT document.title, count(*) AS n FROM label JOIN document USING (doc_id)"
        " WHERE label.labeler = ? AND label.category = ?"
        " GROUP BY document.title ORDER BY n DESC, document.title LIMIT ?",
        (labeler, category, limit),
    )
    return [(title, count) for title, count in rows]


def latest_labeled_documents(conn: sqlite3.Connection, labeler: str, source: str,
                             limit: int) -> list[LabeledDocument]:
    """그 라벨러가 라벨을 붙인 그 출처의 문서를, 최근 날짜부터 limit건까지 돌려준다."""
    rows = conn.execute(
        "SELECT document.*, label.labeler, label.category, label.category_version, label.evidence"
        " FROM label JOIN document USING (doc_id)"
        " WHERE label.labeler = ? AND document.source = ?"
        " ORDER BY document.pub_date DESC, document.doc_id DESC LIMIT ?",
        (labeler, source, limit),
    )
    return [LabeledDocument(document_from_row(row), _to_label(row)) for row in rows]


def documents_with_label(conn: sqlite3.Connection, labeler: str,
                         source: str) -> list[tuple[Document, Label | None]]:
    """그 출처의 문서를 새 것부터, 그 라벨러가 붙인 라벨과 함께 돌려준다. 라벨이 없는 문서는 라벨 자리가 None이다."""
    rows = conn.execute(
        "SELECT document.*, label.labeler, label.category, label.category_version, label.evidence"
        " FROM document LEFT JOIN label ON label.doc_id = document.doc_id AND label.labeler = ?"
        " WHERE document.source = ?"
        " ORDER BY document.pub_date DESC, document.pub_time DESC, document.doc_id DESC",
        (labeler, source),
    )
    return [(document_from_row(row), _to_label(row) if row["labeler"] is not None else None) for row in rows]


_WITHOUT_LABEL = (" FROM document WHERE source = ? AND NOT EXISTS"
                  " (SELECT 1 FROM label WHERE label.doc_id = document.doc_id AND label.labeler = ?)")


def documents_without_label(conn: sqlite3.Connection, labeler: str, source: str,
                            limit: int | None = None) -> list[Document]:
    """그 출처의 문서 가운데 그 라벨러의 라벨이 아직 없는 것을 날짜순으로 돌려준다."""
    rows = conn.execute(
        "SELECT *" + _WITHOUT_LABEL + " ORDER BY pub_date, doc_id LIMIT ?",
        (source, labeler, -1 if limit is None else limit),   # SQLite에서 LIMIT -1은 '끝까지'다
    )
    return [document_from_row(row) for row in rows]


def count_documents_without_label(conn: sqlite3.Connection, labeler: str, source: str) -> int:
    return conn.execute("SELECT count(*)" + _WITHOUT_LABEL, (source, labeler)).fetchone()[0]


def labels_by_document(conn: sqlite3.Connection, labeler: str,
                       doc_ids: Sequence[str]) -> dict[str, Label]:
    """그 라벨러가 그 문서들에 붙인 라벨을 문서 번호로 찾을 수 있게 돌려준다. 라벨이 없는 문서는 빠진다."""
    if not doc_ids:
        return {}
    marks = ", ".join("?" * len(doc_ids))
    rows = conn.execute(f"SELECT * FROM label WHERE labeler = ? AND doc_id IN ({marks})",
                        (labeler, *doc_ids))
    return {row["doc_id"]: _to_label(row) for row in rows}


def count_agreement(conn: sqlite3.Connection, labeler: str, other_labeler: str) -> tuple[int, int]:
    """두 라벨러를 견준다: (범주가 같은 문서 수, 둘 다 라벨을 붙인 문서 수)."""
    same, both = conn.execute(
        "SELECT coalesce(sum(mine.category = theirs.category), 0), count(*)"
        " FROM label AS mine JOIN label AS theirs USING (doc_id)"
        " WHERE mine.labeler = ? AND theirs.labeler = ?",
        (labeler, other_labeler),
    ).fetchone()
    return same, both
