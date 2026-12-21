"""테마 확인을 넣고 세고 찾는 곳 (docs/design.md 22번).

테마 확인: 테마 라벨이 테마 칸으로 보낸 문서가 그 테마의 기사가 맞는지, 확인하는 모델이 한 번 더 답한 것.

지키는 것:
- 테마 라벨 하나에, 확인하는 모델 하나는 결과를 하나만 남긴다. 이미 남긴 결과는 다른 결과로 덮어쓰지 않는다.
- 테마 라벨은 고치지도 지우지도 않는다. 걸러진 문서도 테마 라벨과 결과가 그대로 남아, 나중에 볼 수 있다.

아래 함수들이 함께 받는 넷(theme_group, labeler, confirmer, source)은 "어느 묶음에서, 어느 라벨러가 붙인
테마 라벨에, 어느 확인하는 모델이 낸 결과를, 어느 출처의 문서에서 읽을지"를 뜻한다.
"""
import sqlite3
from collections.abc import Sequence
from datetime import datetime

from kmec.domain.document import Document
from kmec.domain.themes import CONFIRMED, UNREAD_BUCKET, UNRELATED_BUCKET, ThemeConfirmation
from kmec.store.clock import utc_stamp
from kmec.store.db import Conflict, document_from_row, of_stocks

# 테마 라벨마다 이 확인하는 모델의 테마 확인을 붙여 읽는다. 아직 확인을 받지 않았으면 verdict가 비어(NULL) 있다.
_LABELS_WITH_VERDICT = (
    " FROM theme_label JOIN document USING (doc_id)"
    " LEFT JOIN theme_confirmation ON theme_confirmation.doc_id = theme_label.doc_id"
    " AND theme_confirmation.theme_group = theme_label.theme_group"
    " AND theme_confirmation.labeler = theme_label.labeler AND theme_confirmation.confirmer = ?"
    " WHERE theme_label.theme_group = ? AND theme_label.labeler = ? AND document.source = ?")
# 테마 확인을 받지 않는 칸: "관계없음"으로 간 것과 답을 읽지 못한 것. 나머지가 테마 칸이다.
_NO_THEME_BUCKETS = f"('{UNRELATED_BUCKET}', '{UNREAD_BUCKET}')"
_NOT_CONFIRMED_YET = f" AND theme_label.bucket NOT IN {_NO_THEME_BUCKETS} AND theme_confirmation.verdict IS NULL"
_SETTLED = f" AND (theme_label.bucket IN {_NO_THEME_BUCKETS} OR theme_confirmation.verdict IS NOT NULL)"
_CONFIRMED_IN_BUCKET = " AND theme_label.bucket = ? AND theme_confirmation.verdict = ?"
_NEWEST_FIRST = " ORDER BY document.pub_date DESC, document.pub_time DESC, document.doc_id DESC"


def _values(theme_group: str, labeler: str, confirmer: str, source: str) -> tuple[str, ...]:
    """_LABELS_WITH_VERDICT의 물음표에 넣을 값. 글에 물음표가 나오는 순서대로다."""
    return (confirmer, theme_group, labeler, source)


def get_theme_confirmation(conn: sqlite3.Connection, doc_id: str, theme_group: str, labeler: str,
                           confirmer: str) -> ThemeConfirmation | None:
    row = conn.execute(
        "SELECT verdict FROM theme_confirmation"
        " WHERE doc_id = ? AND theme_group = ? AND labeler = ? AND confirmer = ?",
        (doc_id, theme_group, labeler, confirmer)).fetchone()
    if row is None:
        return None
    return ThemeConfirmation(doc_id, theme_group, labeler, confirmer, row["verdict"])


def add_theme_confirmation(conn: sqlite3.Connection, confirmation: ThemeConfirmation, created_at: datetime,
                           run_id: int | None = None) -> bool:
    """테마 확인을 넣는다. 똑같은 것이 이미 있으면 False, 새로 넣었으면 True.

    같은 테마 라벨에 같은 확인하는 모델로 다른 결과를 넣으려 하면 Conflict.
    """
    existing = get_theme_confirmation(conn, confirmation.doc_id, confirmation.theme_group,
                                      confirmation.labeler, confirmation.confirmer)
    if existing is not None:
        if existing == confirmation:
            return False
        raise Conflict(
            f"{confirmation.confirmer}가 {confirmation.doc_id}에 이미 다른 결과를 남겼습니다 "
            f"(있던 것: {existing.verdict}, 넣으려는 것: {confirmation.verdict})"
        )
    try:
        conn.execute(
            "INSERT INTO theme_confirmation (doc_id, theme_group, labeler, confirmer, verdict, run_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (confirmation.doc_id, confirmation.theme_group, confirmation.labeler, confirmation.confirmer,
             confirmation.verdict, run_id, utc_stamp(created_at)),
        )
    except sqlite3.IntegrityError as error:
        raise ValueError(f"테마 확인을 넣을 수 없습니다 (없는 테마 라벨이거나 없는 실행): {error}") from error
    return True


# ── 테마 확인을 붙일 때 ───────────────────────────────────────────────────────

def documents_to_confirm(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str, source: str,
                         limit: int | None = None) -> list[tuple[Document, str]]:
    """테마 칸으로 갔는데 아직 테마 확인을 받지 않은 문서와 그 칸. 날짜순."""
    rows = conn.execute(
        "SELECT document.*, theme_label.bucket AS bucket" + _LABELS_WITH_VERDICT + _NOT_CONFIRMED_YET +
        " ORDER BY document.pub_date, document.doc_id LIMIT ?",
        (*_values(theme_group, labeler, confirmer, source), -1 if limit is None else limit),   # LIMIT -1은 '끝까지'다
    )
    return [(document_from_row(row), row["bucket"]) for row in rows]


def count_documents_to_confirm(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str,
                               source: str) -> int:
    return conn.execute("SELECT count(*)" + _LABELS_WITH_VERDICT + _NOT_CONFIRMED_YET,
                        _values(theme_group, labeler, confirmer, source)).fetchone()[0]


def count_verdicts_by_bucket(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str,
                             source: str) -> dict[str, dict[str, int]]:
    """칸 → (결과 → 문서 수). 테마 확인을 받은 문서만 센다. 한 건도 없는 칸과 결과는 빠진다."""
    rows = conn.execute(
        "SELECT theme_label.bucket, theme_confirmation.verdict, count(*)" + _LABELS_WITH_VERDICT +
        " AND theme_confirmation.verdict IS NOT NULL"
        " GROUP BY theme_label.bucket, theme_confirmation.verdict",
        _values(theme_group, labeler, confirmer, source),
    )
    counts: dict[str, dict[str, int]] = {}
    for bucket, verdict, count in rows:
        counts.setdefault(bucket, {})[verdict] = count
    return counts


def documents_with_verdict(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str,
                           source: str, verdict: str) -> list[tuple[Document, str]]:
    """테마 확인에서 그 결과를 받은 문서와 그 칸. 최근 것부터."""
    rows = conn.execute(
        "SELECT document.*, theme_label.bucket AS bucket" + _LABELS_WITH_VERDICT +
        " AND theme_confirmation.verdict = ?" + _NEWEST_FIRST,
        (*_values(theme_group, labeler, confirmer, source), verdict),
    )
    return [(document_from_row(row), row["bucket"]) for row in rows]


# ── 찾을 때 ───────────────────────────────────────────────────────────────────

def count_settled_documents(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str,
                            source: str, stock_codes: Sequence[str] = ()) -> int:
    """테마별로 다 나눠 둔 문서 수: 테마 라벨이 붙었고, 테마 칸으로 간 것은 테마 확인까지 받은 것.

    종목을 적으면 그 종목들의 문서만 센다.
    """
    only_these_stocks, codes = of_stocks(stock_codes)
    return conn.execute(
        "SELECT count(*)" + _LABELS_WITH_VERDICT + _SETTLED + only_these_stocks,
        (*_values(theme_group, labeler, confirmer, source), *codes)).fetchone()[0]


def count_confirmed_in_bucket(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str,
                              source: str, bucket: str, stock_codes: Sequence[str] = ()) -> int:
    """그 칸으로 가서 확인까지 된 문서 수. 종목을 적으면 그 종목들의 문서만 센다."""
    only_these_stocks, codes = of_stocks(stock_codes)
    return conn.execute(
        "SELECT count(*)" + _LABELS_WITH_VERDICT + _CONFIRMED_IN_BUCKET + only_these_stocks,
        (*_values(theme_group, labeler, confirmer, source), bucket, CONFIRMED, *codes)).fetchone()[0]


def latest_confirmed_in_bucket(conn: sqlite3.Connection, theme_group: str, labeler: str, confirmer: str,
                               source: str, bucket: str, limit: int,
                               stock_codes: Sequence[str] = ()) -> list[Document]:
    """그 칸으로 가서 확인까지 된 문서를 최근 것부터 limit건까지 돌려준다. 종목을 적으면 그 종목들의 문서만 본다."""
    only_these_stocks, codes = of_stocks(stock_codes)
    rows = conn.execute(
        "SELECT document.*" + _LABELS_WITH_VERDICT + _CONFIRMED_IN_BUCKET + only_these_stocks +
        _NEWEST_FIRST + " LIMIT ?",
        (*_values(theme_group, labeler, confirmer, source), bucket, CONFIRMED, *codes, limit),
    )
    return [document_from_row(row) for row in rows]
