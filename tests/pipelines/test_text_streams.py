"""명령의 입력과 출력이 쓰는 글자 표 (docs/troubleshooting.md 2번).

윈도우에서 출력을 파일이나 다른 프로그램으로 넘길 때를 흉내 낸다: 글자 표를 cp949로 둔다.
"""
import importlib
import io
import os
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

import kmec.pipelines
from kmec.pipelines.text_streams import use_utf8_streams

REPO_ROOT = Path(__file__).resolve().parents[2]
OLD_WINDOWS = "cp949"      # 윈도우의 옛 한글 글자 표
LONG_DASH = "\u2014"       # cp949에 없는 글자. 명령들이 "틀림 — ..." 줄에 찍는다
HANGUL = re.compile("[가-힣]")


def old_windows_stream(content: bytes = b"", errors: str = "strict") -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(content), encoding=OLD_WINDOWS, errors=errors)


# ── 함수 하나만 ───────────────────────────────────────────────────────────────

def test_output_can_carry_a_letter_the_old_windows_table_does_not_have(monkeypatch):
    out = old_windows_stream()
    monkeypatch.setattr(sys, "stdout", out)
    use_utf8_streams()
    print(f"틀림 {LONG_DASH} 시험 제목")
    out.flush()
    assert out.buffer.getvalue().decode("utf-8").strip() == f"틀림 {LONG_DASH} 시험 제목"


def test_input_handed_over_in_utf8_is_read_as_typed(monkeypatch):
    monkeypatch.setattr(sys, "stdin", old_windows_stream("태양광 소식 알려 줘\n".encode("utf-8")))
    use_utf8_streams()
    assert sys.stdin.readline().strip() == "태양광 소식 알려 줘"


def test_error_output_is_changed_too_and_keeps_how_it_treats_bad_letters(monkeypatch):
    err = old_windows_stream(errors="backslashreplace")
    monkeypatch.setattr(sys, "stderr", err)
    use_utf8_streams()
    assert (err.encoding, err.errors) == ("utf-8", "backslashreplace")


def test_a_stream_without_a_letter_table_is_left_alone(monkeypatch):
    memory = io.StringIO()
    monkeypatch.setattr(sys, "stdout", memory)
    use_utf8_streams()
    print("그대로")
    assert memory.getvalue() == "그대로\n"


# ── 명령을 따로 띄워서 ─────────────────────────────────────────────────────────

def command_modules() -> list[str]:
    """`python -m <이름>`으로 돌리는 것 모두: main이 있는 실행 묶음과 실행 화면."""
    names = [f"kmec.pipelines.{module.name}" for module in pkgutil.iter_modules(kmec.pipelines.__path__)]
    return [name for name in names if hasattr(importlib.import_module(name), "main")] + ["kmec.serve"]


def run_like_old_windows(module: str, *arguments: str) -> subprocess.CompletedProcess:
    """출력을 넘겨받으며 명령을 돌린다. 파이썬이 cp949로 내보내려 하는 환경이다."""
    env = {name: value for name, value in os.environ.items() if name not in ("PYTHONUTF8", "PYTHONPATH")}
    env |= {"PYTHONPATH": "src", "PYTHONIOENCODING": OLD_WINDOWS}
    return subprocess.run([sys.executable, "-m", module, *arguments], cwd=REPO_ROOT, env=env,
                          capture_output=True, timeout=120)


def test_the_commands_are_all_found():
    assert {"kmec.pipelines.collect", "kmec.pipelines.theme_chat", "kmec.pipelines.real_title_traps",
            "kmec.serve"} <= set(command_modules())
    assert "kmec.pipelines.text_streams" not in command_modules()


@pytest.mark.parametrize("module", command_modules())
def test_every_command_writes_utf8_even_where_python_would_write_the_old_table(module):
    done = run_like_old_windows(module, "--help")
    assert done.returncode == 0, done.stderr[-500:]
    assert HANGUL.search(done.stdout.decode("utf-8"))      # cp949로 적힌 한글은 UTF-8로 읽히지 않는다


def test_a_command_that_prints_the_long_dash_finishes_when_its_output_is_handed_over():
    """고치기 전에는 여기서 UnicodeEncodeError로 멈췄다. 함정 검사는 틀린 함정마다 긴 줄표가 든 줄을 찍는다."""
    done = run_like_old_windows("kmec.pipelines.news_traps")
    printed = done.stdout.decode("utf-8")
    assert b"UnicodeEncodeError" not in done.stderr, done.stderr[-500:]
    assert f"틀림 {LONG_DASH}" in printed
    assert done.returncode == 1                            # 알고도 넣어 둔 함정을 놓쳐 1로 끝나는 것이 정상이다
