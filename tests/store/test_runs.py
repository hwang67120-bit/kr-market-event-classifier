import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kmec.store.db import connect, transaction
from kmec.store.runs import (
    RunStateError,
    current_commit,
    fail_run,
    finish_run,
    get_run,
    last_run,
    record_run,
    runs_started_since,
    start_run,
)

T1 = datetime(2026, 1, 3, 1, 0, tzinfo=timezone.utc)
T2 = T1 + timedelta(minutes=7)
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


def ticking_clock():
    """부를 때마다 1분씩 가는 시계."""
    moments = iter(T1 + timedelta(minutes=n) for n in range(100))
    return lambda: next(moments)


def test_start_then_finish(conn):
    run_id = start_run(conn, "collect", T1, code_commit="abc123", config={"종목": 10})
    started = get_run(conn, run_id)
    assert (started["status"], started["finished_at"], started["counts"]) == ("running", None, {})
    finish_run(conn, run_id, T2, {"added": 120, "skipped": 3})
    finished = get_run(conn, run_id)
    assert finished["kind"] == "collect"
    assert finished["status"] == "ok"
    assert finished["started_at"] == T1.isoformat()
    assert finished["finished_at"] == T2.isoformat()
    assert finished["code_commit"] == "abc123"
    assert finished["config"] == {"종목": 10}
    assert finished["counts"] == {"added": 120, "skipped": 3}
    assert finished["error"] is None


def test_start_then_fail(conn):
    run_id = start_run(conn, "collect", T1)
    fail_run(conn, run_id, T2, "한도 초과", {"added": 5})
    failed = get_run(conn, run_id)
    assert (failed["status"], failed["error"], failed["counts"]) == ("failed", "한도 초과", {"added": 5})


def test_times_are_stored_in_utc(conn):
    seoul = timezone(timedelta(hours=9))
    run_id = start_run(conn, "collect", datetime(2026, 1, 3, 10, 0, tzinfo=seoul))
    assert get_run(conn, run_id)["started_at"] == "2026-01-03T01:00:00+00:00"


def test_a_closed_run_cannot_be_closed_again(conn):
    run_id = start_run(conn, "collect", T1)
    finish_run(conn, run_id, T2, {"added": 1})
    with pytest.raises(RunStateError):
        finish_run(conn, run_id, T2, {"added": 999})
    with pytest.raises(RunStateError):
        fail_run(conn, run_id, T2, "뒤늦은 오류")
    assert get_run(conn, run_id)["counts"] == {"added": 1}


def test_an_unknown_run_cannot_be_closed(conn):
    with pytest.raises(RunStateError):
        finish_run(conn, 999, T2)
    assert get_run(conn, 999) is None


@pytest.mark.parametrize("kind", ["", "  ", None])
def test_kind_is_required(conn, kind):
    with pytest.raises(ValueError):
        start_run(conn, kind, T1)


def test_time_without_zone_is_rejected(conn):
    with pytest.raises(ValueError):
        start_run(conn, "collect", datetime(2026, 1, 3, 1, 0))


def test_config_and_counts_must_be_writable_as_json(conn):
    with pytest.raises(ValueError):
        start_run(conn, "collect", T1, config={"x": {1, 2}})
    run_id = start_run(conn, "collect", T1)
    with pytest.raises(ValueError):
        finish_run(conn, run_id, T2, {"x": object()})
    assert get_run(conn, run_id)["status"] == "running"  # 실패한 마무리는 상태를 바꾸지 않는다


def test_record_run_marks_success(conn):
    with record_run(conn, "normalize", code_commit="abc", config={"a": 1},
                    clock=ticking_clock()) as run:
        assert get_run(conn, run.run_id)["status"] == "running"
        run.counts["documents"] = 40
    record = get_run(conn, run.run_id)
    assert (record["status"], record["counts"], record["config"]) == ("ok", {"documents": 40}, {"a": 1})
    assert record["started_at"] < record["finished_at"]


def test_record_run_marks_failure_and_passes_the_error_on(conn):
    with pytest.raises(ZeroDivisionError):
        with record_run(conn, "normalize", clock=ticking_clock()) as run:
            run.counts["documents"] = 7
            1 / 0
    record = get_run(conn, run.run_id)
    assert record["status"] == "failed"
    assert record["error"].startswith("ZeroDivisionError")
    assert record["counts"] == {"documents": 7}  # 어디까지 했는지 남는다


def test_record_run_survives_a_rolled_back_batch(conn):
    """안쪽 묶음이 취소돼도 '실패했다'는 기록은 남아야 한다."""
    with pytest.raises(RuntimeError):
        with record_run(conn, "normalize", clock=ticking_clock()) as run:
            with transaction(conn):
                raise RuntimeError("묶음 안에서 오류")
    assert get_run(conn, run.run_id)["status"] == "failed"


def test_last_run_picks_the_latest_of_a_kind(conn):
    first = start_run(conn, "collect", T1)
    finish_run(conn, first, T2)
    second = start_run(conn, "collect", T2)
    fail_run(conn, second, T2, "오류")
    other = start_run(conn, "normalize", T2)
    assert last_run(conn, "collect")["run_id"] == second
    assert last_run(conn, "collect", status="ok")["run_id"] == first
    assert last_run(conn, "normalize")["run_id"] == other
    assert last_run(conn, "train") is None
    assert last_run(conn, "normalize", status="ok") is None


def test_runs_started_since_a_moment_are_listed_in_order(conn):
    early = start_run(conn, "collect_news", T1 - timedelta(seconds=1))
    at_the_moment = start_run(conn, "collect_news", T1, config={"request_limit": 5})
    later = start_run(conn, "collect_news", T2)
    finish_run(conn, later, T2, {"requests": 3})
    start_run(conn, "collect_dart", T2)                                   # 다른 종류
    found = runs_started_since(conn, "collect_news", T1)
    assert [run["run_id"] for run in found] == [at_the_moment, later]     # 그 시각에 시작한 것도 든다
    assert early not in [run["run_id"] for run in found]
    assert found[0]["config"] == {"request_limit": 5} and found[1]["counts"] == {"requests": 3}
    assert runs_started_since(conn, "collect_news", T2 + timedelta(seconds=1)) == []


def test_runs_started_since_compares_moments_not_text(conn):
    """초 아래 자리가 있는 시각과 없는 시각, 시간대가 다른 시각이 섞여도 순서가 맞아야 한다."""
    whole_second = start_run(conn, "collect_news", T1)
    a_bit_later = start_run(conn, "collect_news", T1 + timedelta(microseconds=5))
    seoul = timezone(timedelta(hours=9))
    assert [r["run_id"] for r in runs_started_since(conn, "collect_news", T1 + timedelta(microseconds=1))] == [a_bit_later]
    assert [r["run_id"] for r in runs_started_since(conn, "collect_news", T1.astimezone(seoul))] == [whole_second, a_bit_later]


def test_current_commit_of_this_repository():
    commit = current_commit(REPO)
    assert commit is not None
    assert re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", commit)


def test_current_commit_outside_a_repository_is_none(tmp_path):
    assert current_commit(tmp_path) is None


def test_current_commit_marks_uncommitted_changes(tmp_path):
    """커밋하지 않은 변경이 있는 코드로 돌린 실행은 기록에서 구별되어야 한다."""
    def git(*args):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                        *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("1\n", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "first")
    clean = current_commit(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", clean)

    (tmp_path / "a.txt").write_text("2\n", encoding="utf-8")       # 고친 파일
    assert current_commit(tmp_path) == clean + "+dirty"
    git("checkout", "-q", "a.txt")
    assert current_commit(tmp_path) == clean

    (tmp_path / "new.txt").write_text("x\n", encoding="utf-8")     # 새 파일
    assert current_commit(tmp_path) == clean + "+dirty"
