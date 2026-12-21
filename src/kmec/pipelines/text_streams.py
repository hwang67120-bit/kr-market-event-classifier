"""명령의 입력과 출력이 쓰는 글자 표를 UTF-8로 맞춘다.

윈도우에서는 출력을 파일이나 다른 프로그램으로 넘기면 파이썬이 cp949(윈도우의 옛 한글 글자 표)로
글자를 바꾼다. cp949에 없는 글자(긴 줄표, 일부 뉴스 제목의 글자)를 찍으면 명령이 오류로 멈춘다.
넘겨받는 입력도 cp949로 읽어 한글이 깨진다 (docs/troubleshooting.md 2번).
그래서 명령은 시작할 때 use_utf8_streams()를 부른다.
"""
import io
import sys

ENCODING = "utf-8"


def use_utf8_streams() -> None:
    """입력, 출력, 오류 출력의 글자 표를 UTF-8로 맞춘다. 터미널 창에서 치고 볼 때는 달라지는 것이 없다.

    명령이 무엇을 읽거나 찍기 전에 부른다. 글자를 못 바꿀 때 어떻게 할지(errors)는 원래대로 둔다.
    """
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):     # 시험이 바꿔 끼운 것처럼 글자 표가 없는 것은 그대로 둔다
            stream.reconfigure(encoding=ENCODING, errors=stream.errors)
