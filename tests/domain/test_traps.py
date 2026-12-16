import json

import pytest

from kmec.domain.traps import InvalidTraps, Trap, load_traps

TWO_TRAPS = """
[[traps]]
stock = "000001"
title = "<b>시험전자</b>, 공급계약 체결"
expect = "keep"
kind = "회사의 사건"

[[traps]]
stock = "00000A"
title = "코스피 상승 마감"
expect = "drop"
kind = " 시장 기사 "
"""


def write(tmp_path, text):
    path = tmp_path / "news_traps.toml"
    path.write_text(text, encoding="utf-8")
    return path


def trap(**changes):
    values = {"stock": "000001", "title": "시험전자, 공급계약 체결", "expect": "keep", "kind": "회사의 사건"}
    values.update(changes)
    # JSON으로 적은 글자와 숫자는 TOML에서도 같은 뜻이다.
    lines = [f"{name} = {json.dumps(value, ensure_ascii=False)}"
             for name, value in values.items() if value is not None]
    return "[[traps]]\n" + "\n".join(lines) + "\n"


def test_traps_are_read_in_the_order_written(tmp_path):
    assert load_traps(write(tmp_path, TWO_TRAPS)) == (
        Trap("000001", "<b>시험전자</b>, 공급계약 체결", should_be_kept=True, kind="회사의 사건"),
        Trap("00000A", "코스피 상승 마감", should_be_kept=False, kind="시장 기사"),   # 종류의 앞뒤 공백은 뗀다
    )


def test_a_title_is_kept_exactly_as_written(tmp_path):
    """제목은 정제에 받은 그대로 넣어야 하므로, 앞뒤 공백도 꾸밈 글자도 건드리지 않는다."""
    traps = load_traps(write(tmp_path, trap(title="  &quot;시험전자&quot;  ")))
    assert traps[0].title == "  &quot;시험전자&quot;  "


def test_the_same_title_may_be_used_for_two_stocks(tmp_path):
    text = trap(title="두 회사 제목") + trap(stock="000002", title="두 회사 제목")
    assert len(load_traps(write(tmp_path, text))) == 2


@pytest.mark.parametrize("text", [
    "",                                              # 아무것도 없음
    "traps = []\n",                                  # 함정이 없음
    'traps = "x"\n',                                 # 목록이 아님
    TWO_TRAPS + "\n[other]\nx = 1\n",                # 모르는 표
    trap(stock=None),                                # 종목 없음
    trap(title=None),
    trap(expect=None),
    trap(kind=None),
    trap(note="메모"),                               # 모르는 항목
    trap(stock="00001"),                             # 5자리
    trap(stock=1),                                   # 글자가 아님
    trap(title=""),                                  # 빈 제목 (공백만 있는 제목은 된다)
    trap(title=3),
    trap(expect="yes"),                              # keep, drop 이 아님
    trap(expect="KEEP"),
    trap(kind="   "),                                # 빈 종류
    trap() + trap(),                                 # 같은 함정이 두 번
    "".join(trap(title=f"제목 {n}") for n in range(501)),   # 501개
])
def test_a_wrong_trap_file_is_refused(tmp_path, text):
    with pytest.raises(InvalidTraps):
        load_traps(write(tmp_path, text))


def test_a_title_of_only_spaces_is_allowed(tmp_path):
    """빈 제목이 걸러지는지 보는 함정을 만들 수 있어야 한다."""
    assert load_traps(write(tmp_path, trap(title="   ", expect="drop")))[0].title == "   "


def test_five_hundred_traps_are_accepted(tmp_path):
    text = "".join(trap(title=f"제목 {n}") for n in range(500))
    assert len(load_traps(write(tmp_path, text))) == 500
