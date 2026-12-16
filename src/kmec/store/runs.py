"""실행 기록. 모든 실행은 언제, 어떤 코드로, 어떤 설정으로, 몇 건을 했는지 남긴다 (docs/design.md 2번).

쓰는 법:

    with record_run(conn, "collect", code_commit=current_commit(repo), config={...}) as run:
        ...
        run.counts["added"] = 120

끝까지 가면 'ok', 중간에 오류가 나면 'failed'와 오류 내용이 남고 오류는 그대로 다시 올라간다.
프로그램이 죽어서 끝을 기록하지 못한 실행은 'running'으로 남는다.
"""
import json
import sqlite3
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from kmec.store.clock import utc_stamp


class RunStateError(RuntimeError):
    """없는 실행이거나 이미 끝난 실행을 다시 끝내려 했다."""


@dataclass(slots=True)
class Run:
    run_id: int
    counts: dict = field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _json(value: dict, name: str) -> str:
    if not isinstance(value, dict):
        raise ValueError(f"{name}는 이름과 값의 묶음이어야 합니다")
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}를 JSON으로 적을 수 없습니다: {error}") from None


def start_run(conn: sqlite3.Connection, kind: str, started_at: datetime,
              code_commit: str | None = None, config: dict | None = None) -> int:
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("실행의 종류가 비어 있습니다")
    cursor = conn.execute(
        "INSERT INTO run (kind, status, started_at, code_commit, config) VALUES (?, 'running', ?, ?, ?)",
        (kind, utc_stamp(started_at), code_commit, _json(config or {}, "config")),
    )
    return cursor.lastrowid


def _close(conn: sqlite3.Connection, run_id: int, status: str, finished_at: datetime,
           counts: dict, error: str | None) -> None:
    cursor = conn.execute(
        "UPDATE run SET status = ?, finished_at = ?, counts = ?, error = ? "
        "WHERE run_id = ? AND status = 'running'",
        (status, utc_stamp(finished_at), _json(counts, "counts"), error, run_id),
    )
    if cursor.rowcount != 1:
        raise RunStateError(f"진행 중인 실행이 아닙니다: {run_id}")


def finish_run(conn: sqlite3.Connection, run_id: int, finished_at: datetime,
               counts: dict | None = None) -> None:
    _close(conn, run_id, "ok", finished_at, counts or {}, None)


def fail_run(conn: sqlite3.Connection, run_id: int, finished_at: datetime, error: str,
             counts: dict | None = None) -> None:
    _close(conn, run_id, "failed", finished_at, counts or {}, error)


def get_run(conn: sqlite3.Connection, run_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM run WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["config"] = json.loads(record["config"])
    record["counts"] = json.loads(record["counts"])
    return record


def last_run(conn: sqlite3.Connection, kind: str, status: str | None = None) -> dict | None:
    """그 종류의 가장 최근 실행. status를 주면 그 상태인 것 중에서."""
    sql, values = "SELECT run_id FROM run WHERE kind = ?", [kind]
    if status is not None:
        sql += " AND status = ?"
        values.append(status)
    row = conn.execute(sql + " ORDER BY run_id DESC LIMIT 1", values).fetchone()
    return get_run(conn, row[0]) if row is not None else None


def runs_started_since(conn: sqlite3.Connection, kind: str, since: datetime) -> list[dict]:
    """그 종류의 실행 가운데 since 또는 그 뒤에 시작한 것들. 시작한 순서대로."""
    rows = conn.execute(
        "SELECT run_id FROM run WHERE kind = ? AND started_at >= ? ORDER BY run_id",
        (kind, utc_stamp(since)),
    ).fetchall()
    return [get_run(conn, row[0]) for row in rows]


@contextmanager
def record_run(conn: sqlite3.Connection, kind: str, *, code_commit: str | None = None,
               config: dict | None = None,
               clock: Callable[[], datetime] = _utc_now) -> Iterator[Run]:
    """실행 하나를 기록한다. `with transaction(conn):`의 바깥에서 쓴다."""
    run = Run(start_run(conn, kind, clock(), code_commit, config))
    try:
        yield run
    except BaseException as error:
        try:
            counts = json.loads(_json(run.counts, "counts"))
        except ValueError:
            counts = {}
        fail_run(conn, run.run_id, clock(), f"{type(error).__name__}: {error}", counts)
        raise
    finish_run(conn, run.run_id, clock(), run.counts)


def current_commit(repo_dir: Path) -> str | None:
    """지금 코드의 커밋 번호. 커밋하지 않은 변경이 있으면 뒤에 '+dirty'가 붙는다.

    git 저장소가 아니거나 git이 없으면 None.
    """
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True,
                                  text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout if done.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    if head is None:
        return None
    status = git("status", "--porcelain")
    return head.strip() + ("+dirty" if status is None or status.strip() else "")
