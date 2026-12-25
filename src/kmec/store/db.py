"""정제본, 라벨, 테마 라벨, 테마 확인, 예측, 실행 기록을 담는 DB (docs/design.md 4번).

지키는 것:
- 원본 한 건은 문서가 되거나, 사유와 함께 뺀 목록에 들어간다. 둘 다이거나 둘 다 아닐 수 없다.
  (원본 건수 = 문서 건수 + 뺀 건수)
- 이미 들어간 문서, 뺀 기록은 다른 내용으로 덮어쓰지 않는다. 뺀 기록은 그 사유의 규칙을 없앴을 때만
  지우고 문서로 옮긴다 (release_excluded).
- DB 파일은 자기 디스크에 둔다. 공유 폴더에 두지 않는다.
- 표 구성을 바꿀 때는 있던 표를 고치지 않고 새 판에 더한다. 옛 판의 파일은 열 때 새 판으로 올린다.

한 문장씩은 바로 저장된다. 여러 건을 한 번에 넣을 때는 `with transaction(conn):`으로 묶는다.
묶음 안에서 오류가 나면 그 묶음은 전부 취소된다.
"""
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date, time
from pathlib import Path

from kmec.domain.document import SOURCES, Document
from kmec.domain.source_url import source_url
from kmec.domain.themes import VERDICTS

_REASON = re.compile(r"[a-z][a-z0-9_]*")
_SOURCE_LIST = ", ".join(f"'{s}'" for s in SOURCES)
_VERDICT_LIST = ", ".join(f"'{verdict}'" for verdict in VERDICTS)

_TABLES_OF_VERSION_1 = f"""
CREATE TABLE document (
    doc_id      TEXT PRIMARY KEY,
    source      TEXT NOT NULL CHECK (source IN ({_SOURCE_LIST})),
    raw_key     TEXT NOT NULL,
    stock_code  TEXT NOT NULL,
    corp_name   TEXT NOT NULL,
    title       TEXT NOT NULL,
    pub_date    TEXT NOT NULL,
    pub_time    TEXT,
    UNIQUE (source, raw_key)
) STRICT;
CREATE INDEX document_by_date ON document (pub_date);

CREATE TABLE excluded (
    source   TEXT NOT NULL CHECK (source IN ({_SOURCE_LIST})),
    raw_key  TEXT NOT NULL,
    reason   TEXT NOT NULL,
    detail   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (source, raw_key)
) STRICT;

CREATE TABLE run (
    run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    kind         TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('running', 'ok', 'failed')),
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    code_commit  TEXT,
    config       TEXT NOT NULL DEFAULT '{{}}',
    counts       TEXT NOT NULL DEFAULT '{{}}',
    error        TEXT
) STRICT;

CREATE TABLE label (
    doc_id            TEXT NOT NULL REFERENCES document (doc_id),
    labeler           TEXT NOT NULL,
    category          TEXT NOT NULL,
    category_version  INTEGER NOT NULL,
    evidence          TEXT,
    run_id            INTEGER REFERENCES run (run_id),
    created_at        TEXT NOT NULL,
    PRIMARY KEY (doc_id, labeler)
) STRICT;

CREATE TABLE prediction (
    doc_id            TEXT NOT NULL REFERENCES document (doc_id),
    model             TEXT NOT NULL,
    category          TEXT NOT NULL,
    category_version  INTEGER NOT NULL,
    score             REAL,
    run_id            INTEGER REFERENCES run (run_id),
    created_at        TEXT NOT NULL,
    PRIMARY KEY (doc_id, model)
) STRICT;
"""

# 2판(2026-12-21): 테마 라벨. 문서 하나가 한 묶음에서 어느 칸으로 갔나 (docs/design.md 18번).
_TABLES_OF_VERSION_2 = """
CREATE TABLE theme_label (
    doc_id       TEXT NOT NULL REFERENCES document (doc_id),
    theme_group  TEXT NOT NULL,
    labeler      TEXT NOT NULL,
    bucket       TEXT NOT NULL,
    run_id       INTEGER REFERENCES run (run_id),
    created_at   TEXT NOT NULL,
    PRIMARY KEY (doc_id, theme_group, labeler)
) STRICT;
CREATE INDEX theme_label_by_bucket ON theme_label (theme_group, labeler, bucket);
"""

# 3판(2026-12-22): 테마 확인. 테마 칸으로 간 문서가 그 테마의 기사가 맞는지 확인하는 모델이 답한 것
# (docs/design.md 22번). 테마 라벨 하나에, 확인하는 모델(confirmer) 하나가 결과를 하나 남긴다.
_TABLES_OF_VERSION_3 = f"""
CREATE TABLE theme_confirmation (
    doc_id       TEXT NOT NULL,
    theme_group  TEXT NOT NULL,
    labeler      TEXT NOT NULL,
    confirmer    TEXT NOT NULL,
    verdict      TEXT NOT NULL CHECK (verdict IN ({_VERDICT_LIST})),
    run_id       INTEGER REFERENCES run (run_id),
    created_at   TEXT NOT NULL,
    PRIMARY KEY (doc_id, theme_group, labeler, confirmer),
    FOREIGN KEY (doc_id, theme_group, labeler) REFERENCES theme_label (doc_id, theme_group, labeler)
) STRICT;
"""

# 4판(2026-12-22): 뉴스 태그. 뉴스 제목이 다루는 산업과 주제에 붙인 이름표 (docs/design.md 23번).
# 문서 하나에 태그가 여러 개 붙거나 하나도 붙지 않을 수 있어서 표가 둘이다.
# news_tagging 은 "이 문서에 태그를 붙여 보았다"는 표시이고, news_tag 는 붙은 태그 하나하나다.
# 태그가 하나도 붙지 않은 문서도 news_tagging 에는 있다. 그래야 아직 붙여 보지 않은 문서와 구별된다.
_TABLES_OF_VERSION_4 = """
CREATE TABLE news_tagging (
    doc_id          TEXT NOT NULL REFERENCES document (doc_id),
    tagger          TEXT NOT NULL,
    unread_answers  INTEGER NOT NULL CHECK (unread_answers >= 0),
    run_id          INTEGER REFERENCES run (run_id),
    created_at      TEXT NOT NULL,
    PRIMARY KEY (doc_id, tagger)
) STRICT;

CREATE TABLE news_tag (
    doc_id  TEXT NOT NULL,
    tagger  TEXT NOT NULL,
    upper   TEXT NOT NULL CHECK (upper <> ''),
    detail  TEXT NOT NULL,
    PRIMARY KEY (doc_id, tagger, upper, detail),
    FOREIGN KEY (doc_id, tagger) REFERENCES news_tagging (doc_id, tagger)
) STRICT;
CREATE INDEX news_tag_by_tag ON news_tag (tagger, upper, detail);
"""

# 판마다 더한 표. 앞에서부터 차례로 만들면 지금 판의 표 구성이 된다. 이미 적은 판은 고치지 않는다.
_TABLES_BY_VERSION = (_TABLES_OF_VERSION_1, _TABLES_OF_VERSION_2, _TABLES_OF_VERSION_3, _TABLES_OF_VERSION_4)
SCHEMA_VERSION = len(_TABLES_BY_VERSION)


class SchemaMismatch(RuntimeError):
    """DB 파일의 표 구성이 이 코드가 아는 것과 다르다."""


class Conflict(RuntimeError):
    """이미 있는 기록과 어긋나는 내용을 넣으려 했다."""


def connect(db_file: Path) -> sqlite3.Connection:
    """DB를 연다. 파일이 없으면 만들고 표를 만든다. 옛 판의 파일이면 새 판의 표를 더한다."""
    db_file = Path(db_file)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_file, isolation_level=None)  # 한 문장씩 바로 저장
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    _init_schema(conn)
    return conn


def open_for_reading(db_file: Path) -> sqlite3.Connection:
    """DB를 읽기만 하려고 연다. 파일을 만들지 않고, 표 구성도 새 판으로 올리지 않는다. 쓰려 하면 오류가 난다.

    옛 판의 파일도 그대로 연다. 표 구성을 바꿀 때 있던 표는 고치지 않으므로, 옛 판에 있는 표는 지금 코드로 읽을 수 있다.
    옛 판에 없는 표를 읽으려 하면 sqlite3.OperationalError 가 난다.
    파일이 없으면 FileNotFoundError, 표가 없는 파일이거나 이 코드보다 새 판이면 SchemaMismatch.
    """
    db_file = Path(db_file)
    if not db_file.is_file():
        raise FileNotFoundError(f"DB 파일이 없습니다: {db_file}")
    conn = sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
    conn.row_factory = sqlite3.Row
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if not 1 <= version <= SCHEMA_VERSION:
        conn.close()
        raise SchemaMismatch(f"DB의 표 구성 판이 {version}인데 이 코드는 1~{SCHEMA_VERSION}판을 읽습니다")
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    """표 구성을 지금 판으로 맞춘다. 빈 파일이면 모든 판의 표를, 옛 판이면 그 뒤 판의 표만 만든다."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    tables = conn.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
    is_empty_file = version == 0 and tables == 0
    is_older_version = 0 < version < SCHEMA_VERSION
    if not (is_empty_file or is_older_version):
        raise SchemaMismatch(
            f"DB의 표 구성 판이 {version}인데 이 코드는 {SCHEMA_VERSION}을 씁니다 (표 {tables}개)"
        )
    missing_tables = "\n".join(_TABLES_BY_VERSION[version:])
    conn.executescript(f"BEGIN;\n{missing_tables}\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;")


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """여러 건을 한 묶음으로 넣는다. 오류가 나면 묶음 전체를 취소한다."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


# ── 문서 ──────────────────────────────────────────────────────────────────────

def _document_values(doc: Document, raw_key: str) -> tuple:
    return (
        doc.doc_id, doc.source, raw_key, doc.stock_code, doc.corp_name, doc.title,
        doc.pub_date.isoformat(),
        doc.pub_time.isoformat() if doc.pub_time is not None else None,
    )


def document_from_row(row: sqlite3.Row) -> Document:
    """저장된 한 줄을 문서로 바꾼다. 원문 주소는 저장하지 않으므로 원본 키로 다시 만든다."""
    return Document(
        doc_id=row["doc_id"], source=row["source"], stock_code=row["stock_code"],
        corp_name=row["corp_name"], title=row["title"],
        pub_date=date.fromisoformat(row["pub_date"]),
        pub_time=time.fromisoformat(row["pub_time"]) if row["pub_time"] is not None else None,
        source_url=source_url(row["source"], row["raw_key"]),
    )


def _require_key(raw_key: str) -> None:
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise ValueError(f"원본 키가 비어 있습니다: {raw_key!r}")


def add_document(conn: sqlite3.Connection, doc: Document, raw_key: str) -> bool:
    """문서를 넣는다. 똑같은 것이 이미 있으면 False, 새로 넣었으면 True."""
    _require_key(raw_key)
    values = _document_values(doc, raw_key)
    existing = conn.execute("SELECT * FROM document WHERE doc_id = ?", (doc.doc_id,)).fetchone()
    if existing is not None:
        if tuple(existing) == values:
            return False
        raise Conflict(f"같은 번호의 문서가 다른 내용으로 이미 있습니다: {doc.doc_id}")
    if conn.execute("SELECT 1 FROM excluded WHERE source = ? AND raw_key = ?",
                    (doc.source, raw_key)).fetchone():
        raise Conflict(f"이미 뺀 원본입니다: {doc.source} {raw_key}")
    try:
        conn.execute("INSERT INTO document VALUES (?, ?, ?, ?, ?, ?, ?, ?)", values)
    except sqlite3.IntegrityError as error:
        raise Conflict(f"같은 원본이 다른 문서로 이미 있습니다: {doc.source} {raw_key}") from error
    return True


def get_document(conn: sqlite3.Connection, doc_id: str) -> Document | None:
    row = conn.execute("SELECT * FROM document WHERE doc_id = ?", (doc_id,)).fetchone()
    return document_from_row(row) if row is not None else None


def iter_documents(conn: sqlite3.Connection, source: str | None = None,
                   first_day: date | None = None, last_day: date | None = None) -> Iterator[Document]:
    """문서를 날짜순으로 돌려준다. first_day와 last_day는 둘 다 그날을 포함한다."""
    where, values = [], []
    if source is not None:
        where.append("source = ?")
        values.append(source)
    if first_day is not None:
        where.append("pub_date >= ?")
        values.append(first_day.isoformat())
    if last_day is not None:
        where.append("pub_date <= ?")
        values.append(last_day.isoformat())
    sql = "SELECT * FROM document"
    if where:
        sql += " WHERE " + " AND ".join(where)
    for row in conn.execute(sql + " ORDER BY pub_date, doc_id", values):
        yield document_from_row(row)


def of_stocks(stock_codes: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """문서를 그 종목들의 것으로 좁히는 조건과, 조건의 물음표에 넣을 값. 종목을 적지 않으면 좁히지 않는다."""
    if not stock_codes:
        return "", ()
    return f" AND document.stock_code IN ({', '.join('?' * len(stock_codes))})", tuple(stock_codes)


def count_documents(conn: sqlite3.Connection, source: str, stock_codes: Sequence[str] = ()) -> int:
    """그 출처의 문서 수. 종목을 적으면 그 종목들의 문서만 센다."""
    only_these_stocks, codes = of_stocks(stock_codes)
    return conn.execute("SELECT count(*) FROM document WHERE source = ?" + only_these_stocks,
                        (source, *codes)).fetchone()[0]


def latest_documents(conn: sqlite3.Connection, source: str, limit: int,
                     stock_codes: Sequence[str] = ()) -> list[Document]:
    """그 출처의 문서를 최근 것부터 limit건까지 돌려준다. 종목을 적으면 그 종목들의 문서만 본다."""
    only_these_stocks, codes = of_stocks(stock_codes)
    rows = conn.execute(
        "SELECT * FROM document WHERE source = ?" + only_these_stocks +
        " ORDER BY pub_date DESC, pub_time DESC, doc_id DESC LIMIT ?", (source, *codes, limit))
    return [document_from_row(row) for row in rows]


def document_raw_keys(conn: sqlite3.Connection, source: str) -> set[str]:
    """문서가 된 원본의 키들."""
    return {row[0] for row in conn.execute("SELECT raw_key FROM document WHERE source = ?", (source,))}


def documents_per_day(conn: sqlite3.Connection, source: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT pub_date, count(*) FROM document WHERE source = ? GROUP BY pub_date ORDER BY pub_date",
        (source,),
    )
    return {day: count for day, count in rows}


def documents_per_stock(conn: sqlite3.Connection, source: str,
                        stock_codes: Sequence[str] | None = None) -> list[tuple[str, str, int]]:
    """(종목 코드, 회사 이름, 문서 수)의 목록, 문서가 많은 순.

    회사 이름은 그 종목의 가장 최근 문서에 적힌 것이다.
    stock_codes를 주면 그 종목들만, 문서가 0건인 종목도 빼지 않고 돌려준다.
    """
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    rows = conn.execute(
        "SELECT stock_code, corp_name FROM document WHERE source = ? ORDER BY pub_date, doc_id",
        (source,),
    )
    for stock_code, corp_name in rows:
        counts[stock_code] = counts.get(stock_code, 0) + 1
        names[stock_code] = corp_name  # 날짜순으로 읽으므로 마지막에 남는 것이 가장 최근 이름
    if stock_codes is not None:
        counts = {code: counts.get(code, 0) for code in stock_codes}
    table = [(code, names.get(code, ""), count) for code, count in counts.items()]
    return sorted(table, key=lambda row: (-row[2], row[0]))


# ── 뺀 원본 ───────────────────────────────────────────────────────────────────

def add_excluded(conn: sqlite3.Connection, source: str, raw_key: str,
                 reason: str, detail: str = "") -> bool:
    """정제에서 뺀 원본과 사유를 남긴다. 똑같은 기록이 이미 있으면 False."""
    _require_key(raw_key)
    if not isinstance(reason, str) or not _REASON.fullmatch(reason):
        raise ValueError(f"사유는 영문 소문자·숫자·밑줄로 된 짧은 이름이어야 합니다: {reason!r}")
    existing = conn.execute("SELECT reason, detail FROM excluded WHERE source = ? AND raw_key = ?",
                            (source, raw_key)).fetchone()
    if existing is not None:
        if tuple(existing) == (reason, detail):
            return False
        raise Conflict(f"이미 다른 사유로 뺀 원본입니다: {source} {raw_key} ({existing['reason']})")
    if conn.execute("SELECT 1 FROM document WHERE source = ? AND raw_key = ?",
                    (source, raw_key)).fetchone():
        raise Conflict(f"이미 문서로 들어간 원본입니다: {source} {raw_key}")
    try:
        conn.execute("INSERT INTO excluded VALUES (?, ?, ?, ?)", (source, raw_key, reason, detail))
    except sqlite3.IntegrityError as error:
        raise ValueError(f"뺀 기록을 넣을 수 없습니다: {error}") from error
    return True


def release_excluded(conn: sqlite3.Connection, source: str, raw_key: str,
                     retired_reasons: frozenset[str]) -> bool:
    """뺀 원본의 사유가 없앤 규칙의 것이면 뺀 목록에서 지운다. 지웠으면 True.

    지운 원본은 곧바로 문서로 넣어야 한다 (원본 = 문서 + 뺀 것). 다른 사유로 뺀 원본은 건드리지 않는다.
    """
    existing = conn.execute("SELECT reason FROM excluded WHERE source = ? AND raw_key = ?",
                            (source, raw_key)).fetchone()
    if existing is None or existing["reason"] not in retired_reasons:
        return False
    conn.execute("DELETE FROM excluded WHERE source = ? AND raw_key = ?", (source, raw_key))
    return True


def count_excluded(conn: sqlite3.Connection, source: str) -> int:
    return conn.execute("SELECT count(*) FROM excluded WHERE source = ?", (source,)).fetchone()[0]


def excluded_raw_keys(conn: sqlite3.Connection, source: str) -> set[str]:
    """뺀 원본의 키들."""
    return {row[0] for row in conn.execute("SELECT raw_key FROM excluded WHERE source = ?", (source,))}


def exclusion_reasons(conn: sqlite3.Connection, source: str) -> dict[str, str]:
    """뺀 원본의 키 → 사유."""
    rows = conn.execute("SELECT raw_key, reason FROM excluded WHERE source = ?", (source,))
    return {raw_key: reason for raw_key, reason in rows}


def excluded_by_reason(conn: sqlite3.Connection, source: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT reason, count(*) FROM excluded WHERE source = ? GROUP BY reason ORDER BY reason",
        (source,),
    )
    return {reason: count for reason, count in rows}
