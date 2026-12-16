"""화면의 "시험 실행" 단추가 쓰는 코드의 시험."""
import subprocess

import pytest

from kmec.serve import code_tests
from kmec.serve.code_tests import parse_report, run_code_tests

PASSING_FILE = "def test_one():\n    assert True\n\n\ndef test_two():\n    assert True\n"
FAILING_FILE = PASSING_FILE + "\n\ndef test_broken():\n    assert 1 == 2\n"


# ── pytest가 찍은 글 읽기 ─────────────────────────────────────────────────────

@pytest.mark.parametrize("summary, exit_code, expected", [
    ("500 passed in 9.19s", 0, (True, 500, 0, 9.19)),
    ("500 passed, 1 warning in 9.19s", 0, (True, 500, 0, 9.19)),
    ("1 failed, 499 passed in 9.50s", 1, (False, 499, 1, 9.5)),
    ("2 failed, 3 passed, 1 error in 0.40s", 1, (False, 3, 3, 0.4)),
    ("2 errors in 0.31s", 2, (False, 0, 2, 0.31)),
    ("no tests ran in 0.01s", 5, (False, 0, 0, 0.01)),
    ("/usr/bin/python: No module named pytest", 1, (False, 0, 0, None)),
])
def test_summary_line_is_read(summary, exit_code, expected):
    report = parse_report(f"....\n{summary}\n", exit_code)
    assert (report.ok, report.passed, report.failed, report.seconds) == expected
    assert report.summary == summary


def test_passing_counts_are_not_enough_when_pytest_exits_with_an_error():
    assert parse_report("3 passed in 0.1s", exit_code=1).ok is False


def test_a_run_that_passed_nothing_is_not_ok():
    assert parse_report("no tests ran in 0.01s", exit_code=0).ok is False


def test_names_of_failed_tests_are_collected_without_their_reasons():
    output = ("..F\n"
              "FAILED tests/test_a.py::test_broken - assert 1 == 2\n"
              "ERROR tests/test_b.py::test_setup - RuntimeError: 비밀 값\n"
              "1 failed, 2 passed, 1 error in 0.10s\n")
    report = parse_report(output, 1)
    assert report.failed_tests == ("tests/test_a.py::test_broken", "tests/test_b.py::test_setup")


def test_only_the_first_failed_names_are_kept():
    lines = [f"FAILED tests/test_a.py::test_{n} - x" for n in range(30)]
    report = parse_report("\n".join(lines + ["30 failed in 1.00s"]), 1)
    assert len(report.failed_tests) == 20
    assert report.failed == 30


def test_empty_output_is_reported_as_not_ok():
    report = parse_report("", 1)
    assert (report.ok, report.passed, report.summary) == (False, 0, "시험이 아무것도 찍지 않았습니다")


# ── 실제로 돌려 보기 (임시 폴더의 작은 시험 파일로) ───────────────────────────

def test_passing_tests_are_run_and_counted(tmp_path):
    (tmp_path / "test_sample.py").write_text(PASSING_FILE, encoding="utf-8")
    report = run_code_tests(tmp_path)
    assert (report.ok, report.passed, report.failed, report.failed_tests) == (True, 2, 0, ())
    assert report.seconds is not None


def test_a_failing_test_is_named(tmp_path):
    (tmp_path / "test_sample.py").write_text(FAILING_FILE, encoding="utf-8")
    report = run_code_tests(tmp_path)
    assert (report.ok, report.passed, report.failed) == (False, 2, 1)
    assert report.failed_tests == ("test_sample.py::test_broken",)


def test_running_tests_leaves_no_cache_folder(tmp_path):
    (tmp_path / "test_sample.py").write_text(PASSING_FILE, encoding="utf-8")
    run_code_tests(tmp_path)
    assert not (tmp_path / ".pytest_cache").exists()


def test_tests_that_take_too_long_are_stopped(tmp_path, monkeypatch):
    def too_slow(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(code_tests.subprocess, "run", too_slow)
    report = run_code_tests(tmp_path, timeout_seconds=3)
    assert (report.ok, report.passed, report.failed) == (False, 0, 0)
    assert report.summary == "3초 안에 끝나지 않아 멈췄습니다"


def test_tests_run_in_the_given_folder_with_a_time_limit(tmp_path, monkeypatch):
    seen = {}

    def recording_run(command, **options):
        seen.update(options, command=command)
        return subprocess.CompletedProcess(command, 0, stdout="1 passed in 0.01s\n", stderr="")

    monkeypatch.setattr(code_tests.subprocess, "run", recording_run)
    run_code_tests(tmp_path)
    assert (seen["cwd"], seen["timeout"]) == (tmp_path, 600)
    assert seen["command"][1:3] == ["-m", "pytest"]
