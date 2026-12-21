"""테마 라벨을 넣고 세고 찾는 곳 (docs/design.md 18번).

테마 라벨: 문서 하나가 한 묶음에서 어느 칸으로 갔는지 적어 둔 것.

지키는 것:
- 한 문서에, 한 묶음에서, 한 라벨러는 칸을 하나만 붙인다.
- 이미 붙은 칸은 다른 칸으로 덮어쓰지 않는다. 묶음이나 조건이 바뀌면 다른 묶음, 다른 라벨러로 새로 붙인다.
"""
import sqlite3
from collections.abc import Sequence
from datetime import datetime

from kmec.domain.document import Document
from kmec.domain.themes import ThemeLabel
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, document_from_row, of_stocks

# 어느 묶음에서 누가 붙인 라벨인지, 그리고 어느 출처의 문서인지로 고르는 조건
_OF_THIS_KIND = "theme_label.theme_group = ? AND theme_label.labeler = ? AND document.source = ?"
_WITHOUT_LABEL = (" FROM document WHERE source = ? AND NOT EXISTS (SELECT 1 FROM theme_label"
                  " WHERE theme_label.doc_id = document.doc_id"
                  " AND theme_label.theme_group = ? AND theme_label.labeler = ?)")


def get_theme_label(conn: sqlite3.Connection, doc_id: str, theme_group: str,
                    labeler: str) -> ThemeLabel | None:
    row = conn.execute(
        "SELECT bucket FROM theme_label WHERE doc_id = ? AND theme_group = ? AND labeler = ?",
        (doc_id, theme_group, labeler)).fetchone()
    return ThemeLabel(doc_id, theme_group, labeler, row["bucket"]) if row is not None else None


def add_theme_label(conn: sqlite3.Connection, label: ThemeLabel, created_at: datetime,
                    run_id: int | None = None) -> bool:
    """테마 라벨을 넣는다. 똑같은 것이 이미 있으면 False, 새로 넣었으면 True.

    같은 문서에 같은 묶음, 같은 라벨러로 다른 칸을 붙이려 하면 Conflict.
    """
    existing = get_theme_label(conn, label.doc_id, label.theme_group, label.labeler)
    if existing is not None:
        if existing == label:
            return False
        raise Conflict(
            f"{label.labeler}가 {label.doc_id}에 이미 다른 칸을 붙였습니다 "
            f"(있던 것: {existing.bucket}, 넣으려는 것: {label.bucket})"
        )
    try:
        conn.execute(
            "INSERT INTO theme_label (doc_id, theme_group, labeler, bucket, run_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (label.doc_id, label.theme_group, label.labeler, label.bucket, run_id, utc_stamp(created_at)),
        )
    except sqlite3.IntegrityError as error:
        raise ValueError(f"테마 라벨을 넣을 수 없습니다 (없는 문서이거나 없는 실행): {error}") from error
    return True


def documents_without_theme_label(conn: sqlite3.Connection, theme_group: str, labeler: str,
                                  source: str, limit: int | None = None) -> list[Document]:
    """그 출처의 문서 가운데 이 묶음, 이 라벨러의 테마 라벨이 아직 없는 것을 날짜순으로 돌려준다."""
    rows = conn.execute(
        "SELECT *" + _WITHOUT_LABEL + " ORDER BY pub_date, doc_id LIMIT ?",
        (source, theme_group, labeler, -1 if limit is None else limit),   # SQLite에서 LIMIT -1은 '끝까지'다
    )
    return [document_from_row(row) for row in rows]


def count_documents_without_theme_label(conn: sqlite3.Connection, theme_group: str, labeler: str,
                                        source: str) -> int:
    return conn.execute("SELECT count(*)" + _WITHOUT_LABEL, (source, theme_group, labeler)).fetchone()[0]


def count_theme_labels_by_bucket(conn: sqlite3.Connection, theme_group: str, labeler: str,
                                 source: str, stock_codes: Sequence[str] = ()) -> dict[str, int]:
    """칸 → 그 칸으로 간 그 출처의 문서 수. 한 건도 가지 않은 칸은 빠진다.

    종목을 적으면 그 종목들의 문서만 센다.
    """
    only_these_stocks, codes = of_stocks(stock_codes)
    rows = conn.execute(
        "SELECT theme_label.bucket, count(*) FROM theme_label JOIN document USING (doc_id)"
        f" WHERE {_OF_THIS_KIND}{only_these_stocks} GROUP BY theme_label.bucket ORDER BY theme_label.bucket",
        (theme_group, labeler, source, *codes),
    )
    return {bucket: count for bucket, count in rows}


def latest_documents_in_bucket(conn: sqlite3.Connection, theme_group: str, labeler: str, source: str,
                               bucket: str, limit: int, stock_codes: Sequence[str] = ()) -> list[Document]:
    """그 칸으로 간 그 출처의 문서를 최근 것부터 limit건까지 돌려준다. 종목을 적으면 그 종목들의 문서만 본다."""
    only_these_stocks, codes = of_stocks(stock_codes)
    rows = conn.execute(
        "SELECT document.* FROM theme_label JOIN document USING (doc_id)"
        f" WHERE {_OF_THIS_KIND} AND theme_label.bucket = ?{only_these_stocks}"
        " ORDER BY document.pub_date DESC, document.pub_time DESC, document.doc_id DESC LIMIT ?",
        (theme_group, labeler, source, bucket, *codes, limit),
    )
    return [document_from_row(row) for row in rows]
