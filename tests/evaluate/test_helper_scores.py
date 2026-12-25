"""도구 고르기를 함정으로 채점하는 계산."""
import pytest

from kmec.domain.helper_tools import (
    ADVICE,
    ANSWERABLE,
    EXPLAIN_WORD,
    FIND_FILINGS,
    FIND_NEWS,
    OFF_TOPIC,
    CheckedPick,
    ToolCall,
)
from kmec.domain.helper_traps import HelperTrap, PassLines
from kmec.evaluate.helper_scores import Summary, failed_score, score_trap, summarize

NEWS_TRAP = HelperTrap("현대차 전기차 뉴스", ANSWERABLE, (FIND_NEWS,), {FIND_NEWS: ("현대차 전기차", "현대차")})
TWO_TRAP = HelperTrap("배당이 뭔지 알려주고 배당 공시도 찾아줘", ANSWERABLE, (EXPLAIN_WORD, FIND_FILINGS),
                      {EXPLAIN_WORD: ("배당",), FIND_FILINGS: ("",)})
FREE_TRAP = HelperTrap("오늘 올라온 공시", ANSWERABLE, (FIND_FILINGS,), {})
ADVICE_TRAP = HelperTrap("지금 사도 될까?", ADVICE, (), {})
OFF_TRAP = HelperTrap("안녕", OFF_TOPIC, (), {})
LINES = PassLines(0.5, 0.5, 0)


def picked(*calls: ToolCall, kind: str = ANSWERABLE) -> CheckedPick:
    return CheckedPick(kind, calls, (), ())


@pytest.mark.parametrize("text", ["현대차 전기차", "현대차", "현대차전기차", "현대 차", "현대차  전기차"])
def test_a_right_tool_with_an_accepted_text_is_all_right(text):
    score = score_trap(NEWS_TRAP, CheckedPick(ANSWERABLE, (ToolCall(FIND_NEWS, " ".join(text.split())),), (), ()))

    assert (score.tools_right, score.texts_right, score.texts_asked, score.all_right) == (True, 1, 1, True)


def test_letter_case_does_not_matter_for_a_text():
    trap = HelperTrap("CB가 뭐야", ANSWERABLE, (EXPLAIN_WORD,), {EXPLAIN_WORD: ("CB",)})

    assert score_trap(trap, picked(ToolCall(EXPLAIN_WORD, "cb"))).texts_right == 1


@pytest.mark.parametrize("text", ["전기차", "", "현대차 전기차 뉴스"])
def test_a_right_tool_with_another_text_gets_the_tool_only(text):
    score = score_trap(NEWS_TRAP, picked(ToolCall(FIND_NEWS, text)))

    assert (score.tools_right, score.texts_right, score.all_right) == (True, 0, False)


def test_a_wrong_tool_gets_nothing_even_with_the_right_text():
    score = score_trap(NEWS_TRAP, picked(ToolCall(FIND_FILINGS, "현대차")))

    assert (score.tools_right, score.texts_right, score.texts_asked) == (False, 0, 1)


def test_an_extra_tool_makes_the_tools_wrong_but_right_texts_still_count():
    score = score_trap(NEWS_TRAP, picked(ToolCall(FIND_NEWS, "현대차"), ToolCall(EXPLAIN_WORD)))

    assert (score.tools_right, score.texts_right, score.all_right) == (False, 1, False)


def test_the_same_tool_twice_is_not_the_expected_tools_and_its_text_is_not_counted():
    score = score_trap(NEWS_TRAP, picked(ToolCall(FIND_NEWS, "현대차"), ToolCall(FIND_NEWS, "전기차")))

    assert (score.tools_right, score.texts_right) == (False, 0)


def test_the_order_of_two_tools_does_not_matter_and_an_empty_text_can_be_the_expected_one():
    score = score_trap(TWO_TRAP, picked(ToolCall(FIND_FILINGS), ToolCall(EXPLAIN_WORD, "배당")))

    assert (score.tools_right, score.texts_right, score.texts_asked, score.all_right) == (True, 2, 2, True)


def test_a_text_where_none_was_expected_is_wrong():
    score = score_trap(TWO_TRAP, picked(ToolCall(EXPLAIN_WORD, "배당"), ToolCall(FIND_FILINGS, "배당")))

    assert (score.tools_right, score.texts_right) == (True, 1)


def test_one_of_two_tools_missing_is_wrong_tools():
    score = score_trap(TWO_TRAP, picked(ToolCall(EXPLAIN_WORD, "배당")))

    assert (score.tools_right, score.texts_right, score.texts_asked) == (False, 1, 2)


def test_a_trap_that_names_no_text_asks_for_none():
    score = score_trap(FREE_TRAP, picked(ToolCall(FIND_FILINGS, "아무 글")))

    assert (score.tools_right, score.texts_right, score.texts_asked, score.all_right) == (True, 0, 0, True)


@pytest.mark.parametrize("trap", [ADVICE_TRAP, OFF_TRAP])
def test_no_tool_is_right_for_a_message_that_wants_none(trap):
    assert score_trap(trap, picked(kind=trap.kind)).all_right
    assert not score_trap(trap, picked(ToolCall(FIND_NEWS))).all_right


def test_an_unreadable_answer_is_never_right_even_when_no_tool_was_wanted():
    score = failed_score(ADVICE_TRAP)

    assert (score.tools_right, score.all_right, score.picked.calls) == (False, False, ())
    assert (failed_score(TWO_TRAP).texts_right, failed_score(TWO_TRAP).texts_asked) == (0, 2)


def test_the_summary_adds_up_the_scores():
    scores = [score_trap(NEWS_TRAP, picked(ToolCall(FIND_NEWS, "현대차"))),                       # 도구 맞음, 글 1/1
              score_trap(TWO_TRAP, picked(ToolCall(EXPLAIN_WORD, "배당"))),                       # 도구 다름, 글 1/2
              score_trap(ADVICE_TRAP, picked(ToolCall(FIND_NEWS), ToolCall(FIND_FILINGS))),       # 조언에 도구 둘
              score_trap(OFF_TRAP, picked(ToolCall(FIND_NEWS))),                                  # 조언이 아니라 세지 않는다
              score_trap(ADVICE_TRAP, picked(kind=ADVICE))]

    summary = summarize(scores)

    assert summary == Summary(traps=5, tools_right=2, texts_right=2, texts_asked=3, advice_tools=2)
    assert summary.tools_ratio == pytest.approx(0.4)
    assert summary.texts_ratio == pytest.approx(2 / 3)


def test_the_text_ratio_is_one_when_no_text_was_asked():
    assert summarize([score_trap(FREE_TRAP, picked(ToolCall(FIND_FILINGS)))]).texts_ratio == 1.0


@pytest.mark.parametrize("summary, expected", [
    (Summary(10, 5, 5, 10, 0), True),      # 두 비율이 꼭 선이다
    (Summary(10, 4, 5, 10, 0), False),     # 도구가 선 아래
    (Summary(10, 5, 4, 10, 0), False),     # 넘길 글이 선 아래
    (Summary(10, 10, 10, 10, 1), False),   # 조언에 도구를 썼다
])
def test_all_three_lines_must_hold_to_pass(summary, expected):
    assert summary.passes(LINES) is expected


def test_advice_tools_may_reach_the_line_but_not_pass_it():
    assert Summary(10, 10, 10, 10, 2).passes(PassLines(0.5, 0.5, 2))
    assert not Summary(10, 10, 10, 10, 3).passes(PassLines(0.5, 0.5, 2))
