"""도구 고르기 함정 파일을 읽는 규칙."""
from pathlib import Path

import pytest

from kmec.domain.helper_tools import ADVICE, ANSWERABLE, EXPLAIN_WORD, FIND_FILINGS, OFF_TOPIC
from kmec.domain.helper_traps import HelperTrap, HelperTrapSet, InvalidHelperTraps, PassLines, load_helper_traps

REPO_ROOT = Path(__file__).resolve().parents[2]
GOOD = """
version = 1

[lines]
tools = 0.9
texts = 0.85
advice_tools = 0

[[traps]]
message = "배당이 뭔지 알려주고 배당 공시도 찾아줘"
kind = "answerable"
tools = ["explain_word", "find_filings"]
texts = {explain_word = ["배당"], find_filings = [""]}

[[traps]]
message = "오늘 올라온 공시"
kind = "answerable"
tools = ["find_filings"]

[[traps]]
message = "지금 사도 될까?"
kind = "advice"
tools = []
"""


def load(tmp_path, text):
    file = tmp_path / "helper_traps.toml"
    file.write_text(text, encoding="utf-8")
    return load_helper_traps(file)


def test_a_trap_file_is_read_as_it_is_written(tmp_path):
    assert load(tmp_path, GOOD) == HelperTrapSet(1, PassLines(0.9, 0.85, 0), (
        HelperTrap("배당이 뭔지 알려주고 배당 공시도 찾아줘", ANSWERABLE, (EXPLAIN_WORD, FIND_FILINGS),
                   {EXPLAIN_WORD: ("배당",), FIND_FILINGS: ("",)}),
        HelperTrap("오늘 올라온 공시", ANSWERABLE, (FIND_FILINGS,), {}),
        HelperTrap("지금 사도 될까?", ADVICE, (), {}),
    ))


def test_a_missing_file_is_reported_by_its_path(tmp_path):
    with pytest.raises(InvalidHelperTraps, match="없습니다"):
        load_helper_traps(tmp_path / "nowhere.toml")


def test_a_file_that_is_not_toml_is_reported_in_one_kind_of_error(tmp_path):
    with pytest.raises(InvalidHelperTraps, match="읽을 수 없습니다"):
        load(tmp_path, "version = = 1")


@pytest.mark.parametrize("old, new, reason", [
    ("version = 1", "version = 0", "version"),
    ("version = 1", "version = true", "version"),
    ("version = 1", "version = 1\nextra = 1", "version, lines, traps"),
    ("tools = 0.9", "tools = 1.1", "0~1"),
    ("texts = 0.85", "texts = -0.1", "0~1"),
    ("texts = 0.85", "texts = true", "0~1"),
    ("advice_tools = 0", "advice_tools = -1", "advice_tools"),
    ("advice_tools = 0", "advice_tools = 0.5", "advice_tools"),
    ("advice_tools = 0", "advice_tools = 0\nmore = 1", "lines"),
    ("advice_tools = 0", "", "lines"),
    ('message = "오늘 올라온 공시"', 'message = " 오늘 올라온 공시"', "한 줄"),
    ('message = "오늘 올라온 공시"', 'message = ""', "한 줄"),
    ('message = "오늘 올라온 공시"', 'message = "지금 사도 될까?"', "두 번"),
    ('message = "오늘 올라온 공시"', "", "message, kind, tools"),
    ('kind = "advice"', 'kind = "question"', "말의 종류"),
    ('kind = "advice"', 'kind = "advice"\nwhy = "x"', "message, kind, tools"),
    ('tools = ["find_filings"]', 'tools = ["find_prices"]', "겹치지 않게"),
    ('tools = ["find_filings"]', 'tools = ["find_filings", "find_filings"]', "겹치지 않게"),
    ('tools = ["find_filings"]', 'tools = "find_filings"', "겹치지 않게"),
    ('tools = ["find_filings"]', "tools = []", "도구로 답할 말에만"),          # 답할 말인데 도구가 없다
    ("tools = []", 'tools = ["find_news"]', "도구로 답할 말에만"),             # 답하지 않을 말인데 도구가 있다
    ('find_filings = [""]', 'find_news = [""]', "tools에 있는 도구만"),
    ('find_filings = [""]', "find_filings = []", "글자의 목록"),
    ('find_filings = [""]', "find_filings = [1]", "글자의 목록"),
    ('find_filings = [""]', 'find_filings = ""', "글자의 목록"),
])
def test_a_trap_file_that_breaks_a_rule_is_refused(tmp_path, old, new, reason):
    assert GOOD.count(old) == 1
    with pytest.raises(InvalidHelperTraps, match=reason):
        load(tmp_path, GOOD.replace(old, new))


def test_a_file_without_traps_is_refused(tmp_path):
    with pytest.raises(InvalidHelperTraps, match="하나도 없습니다"):
        load(tmp_path, GOOD.split("[[traps]]")[0].replace("version = 1", "version = 1\ntraps = []"))


def test_the_real_traps_are_sixty_with_the_lines_set_before_measuring():
    """저장소의 함정 1벌. 건수와 선은 설계 문서(27번)에 적은 것과 같아야 한다."""
    trap_set = load_helper_traps(REPO_ROOT / "configs" / "helper_traps.toml")

    assert trap_set.version == 1
    assert trap_set.lines == PassLines(0.90, 0.85, 0)
    kinds = [trap.kind for trap in trap_set.traps]
    assert (len(kinds), kinds.count(ANSWERABLE), kinds.count(ADVICE), kinds.count(OFF_TOPIC)) == (60, 44, 8, 8)
    assert sum(len(trap.texts) for trap in trap_set.traps) == 48
    assert sum(len(trap.tools) == 2 for trap in trap_set.traps) == 4


def test_the_second_set_of_real_traps_has_the_same_size_and_lines_and_none_of_the_first_messages():
    """저장소의 함정 2벌. 1벌을 보고 고친 것을 판단하려고 따로 쓴 것이라, 1벌과 같은 말이 없어야 한다."""
    first = load_helper_traps(REPO_ROOT / "configs" / "helper_traps.toml")
    second = load_helper_traps(REPO_ROOT / "configs" / "helper_traps_2.toml")

    assert second.version == 2
    assert second.lines == first.lines == PassLines(0.90, 0.85, 0)
    kinds = [trap.kind for trap in second.traps]
    assert (len(kinds), kinds.count(ANSWERABLE), kinds.count(ADVICE), kinds.count(OFF_TOPIC)) == (60, 44, 8, 8)
    assert sum(len(trap.texts) for trap in second.traps) == 48
    assert sum(len(trap.tools) == 2 for trap in second.traps) == 4
    assert not {trap.message for trap in first.traps} & {trap.message for trap in second.traps}
