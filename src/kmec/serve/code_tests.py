"""코드 시험(pytest)을 돌려 통과한 수와 실패한 수를 읽는다. 화면의 "시험 실행" 단추가 쓴다."""
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 600
_MAX_FAILED_NAMES = 20

# pytest의 마지막 줄 예: "1 failed, 499 passed, 1 warning in 9.50s"
_COUNT = re.compile(r"(\d+) (passed|failed|errors?)\b")
_SECONDS = re.compile(r" in ([0-9.]+)s")
# -rfE 를 주면 실패한 시험마다 "FAILED tests/x.py::이름 - 사유" 줄이 나온다.
_FAILED_LINE = re.compile(r"^(?:FAILED|ERROR) (\S+)")


@dataclass(frozen=True, slots=True)
class CodeTestReport:
    ok: bool                        # 하나 이상 통과했고 실패가 없다
    passed: int
    failed: int                     # 실패와 오류를 합친 수
    seconds: float | None
    summary: str                    # pytest의 마지막 줄, 또는 돌리지 못한 이유
    failed_tests: tuple[str, ...]   # 실패한 시험의 이름 (많으면 앞의 몇 개만)


def parse_report(output: str, exit_code: int) -> CodeTestReport:
    """pytest가 찍은 글에서 건수를 읽는다."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    summary = lines[-1] if lines else "시험이 아무것도 찍지 않았습니다"
    counts = {"passed": 0, "failed": 0, "error": 0}
    for number, word in _COUNT.findall(summary):
        counts[word.removesuffix("s") if word.startswith("error") else word] += int(number)
    failed = counts["failed"] + counts["error"]
    seconds = _SECONDS.search(summary)
    failed_tests = [match.group(1) for line in lines if (match := _FAILED_LINE.match(line))]
    return CodeTestReport(
        ok=exit_code == 0 and counts["passed"] > 0 and failed == 0,
        passed=counts["passed"],
        failed=failed,
        seconds=float(seconds.group(1)) if seconds else None,
        summary=summary,
        failed_tests=tuple(failed_tests[:_MAX_FAILED_NAMES]),
    )


def run_code_tests(repo_dir: Path, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> CodeTestReport:
    """저장소 폴더에서 코드 시험을 모두 돌린다. 인터넷과 GPU를 쓰지 않는다."""
    command = [sys.executable, "-m", "pytest", "-q", "--tb=no", "-rfE", "-p", "no:cacheprovider"]
    try:
        done = subprocess.run(command, cwd=repo_dir, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        return CodeTestReport(ok=False, passed=0, failed=0, seconds=None,
                              summary=f"{timeout_seconds:g}초 안에 끝나지 않아 멈췄습니다",
                              failed_tests=())
    return parse_report(done.stdout or done.stderr, done.returncode)
