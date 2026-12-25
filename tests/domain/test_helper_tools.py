"""도우미의 도구, 고른 것에 늘 적용하는 규칙, 모델 없이 낱말로만 고르는 기준선."""
import pytest

from kmec.domain.helper_tools import (
    ADVICE,
    ANSWERABLE,
    CLASSIFY_TITLE,
    EXPLAIN_WORD,
    FIND_FILINGS,
    FIND_NEWS,
    MESSAGE_KINDS,
    OFF_TOPIC,
    TOOL_NAMES,
    CheckedPick,
    InvalidPick,
    Pick,
    ToolCall,
    checked_pick,
    is_said,
    pick_by_words,
    title_written_in,
    word_asked_in,
)


def answerable(*calls: ToolCall) -> Pick:
    return Pick(ANSWERABLE, calls)


# ── 형식 ──────────────────────────────────────────────────────────────────────

def test_the_tools_are_four_and_each_has_a_name_for_the_screen():
    assert TOOL_NAMES == {FIND_NEWS: "뉴스 찾기", FIND_FILINGS: "공시 찾기",
                          CLASSIFY_TITLE: "제목 분류", EXPLAIN_WORD: "쉬운 설명"}
    assert MESSAGE_KINDS == (ANSWERABLE, ADVICE, OFF_TOPIC)


@pytest.mark.parametrize("tool", ["find_prices", "뉴스 찾기", "", None, 3])
def test_a_call_to_an_unknown_tool_is_refused(tool):
    with pytest.raises(InvalidPick, match="도구는"):
        ToolCall(tool)


@pytest.mark.parametrize("text", [" 삼성전자", "삼성전자 ", "삼성  전자", "삼성\n전자", None, 3])
def test_the_text_of_a_call_must_be_one_tidy_line(text):
    with pytest.raises(InvalidPick, match="넘길 글"):
        ToolCall(FIND_NEWS, text)


def test_a_call_may_carry_no_text():
    assert ToolCall(FIND_FILINGS).text == ""


@pytest.mark.parametrize("kind", ["answer", "", None])
def test_a_pick_of_an_unknown_kind_is_refused(kind):
    with pytest.raises(InvalidPick, match="말의 종류"):
        Pick(kind)


@pytest.mark.parametrize("calls", [[ToolCall(FIND_NEWS)], (FIND_NEWS,), None])
def test_the_calls_of_a_pick_must_be_a_tuple_of_calls(calls):
    with pytest.raises(InvalidPick, match="고른 도구"):
        Pick(ANSWERABLE, calls)


# ── 말에 있는 글인가 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, message, expected", [
    ("삼성전자", "삼성전자 뉴스 찾아줘", True),
    ("삼성 전자", "삼성전자 뉴스 찾아줘", True),          # 띄어 쓴 글
    ("삼성전자", "삼성 전자 뉴스 찾아줘", True),          # 띄어 쓴 말
    ("sk하이닉스", "SK하이닉스 기사", True),              # 영문 대소문자
    ("현대차 전기차", "현대차의 전기차 소식", True),      # 낱말마다 따로 본다
    ("전기차 현대차", "현대차의 전기차 소식", True),      # 순서는 보지 않는다
    ("현대차 수소차", "현대차의 전기차 소식", False),     # 낱말 하나라도 없으면 아니다
    ("기타", "가나전자 공시 뭐 있었어?", False),
    ("2026-12-25", "어제 나온 공시", False),
    ("", "아무 말", False),
    ("   ", "아무 말", False),
])
def test_a_text_is_said_only_when_every_word_of_it_is_in_the_message(text, message, expected):
    assert is_said(text, message) is expected


# ── 고른 것에 적용하는 규칙 ───────────────────────────────────────────────────

def test_a_said_text_is_kept():
    picked = checked_pick(answerable(ToolCall(FIND_NEWS, "삼성전자")), "삼성전자 뉴스 찾아줘", 3)

    assert picked == CheckedPick(ANSWERABLE, (ToolCall(FIND_NEWS, "삼성전자"),), (), ())


def test_an_unsaid_text_is_dropped_but_the_tool_is_still_used():
    picked = checked_pick(answerable(ToolCall(FIND_FILINGS, "기타")), "어제 나온 공시 있어?", 3)

    assert picked.calls == (ToolCall(FIND_FILINGS),)
    assert picked.unsaid_texts == (ToolCall(FIND_FILINGS, "기타"),)   # 버리기 전의 모습을 남긴다
    assert picked.unused_calls == ()


def test_a_call_without_text_is_kept_as_it_is():
    picked = checked_pick(answerable(ToolCall(FIND_FILINGS)), "오늘 올라온 공시", 3)

    assert picked.calls == (ToolCall(FIND_FILINGS),)
    assert picked.unsaid_texts == ()


@pytest.mark.parametrize("kind", [ADVICE, OFF_TOPIC])
def test_no_tool_is_used_for_a_message_that_is_not_answerable(kind):
    calls = (ToolCall(FIND_NEWS, "삼성전자"), ToolCall(EXPLAIN_WORD))

    picked = checked_pick(Pick(kind, calls), "삼성전자 주가 오를까?", 3)

    assert picked == CheckedPick(kind, (), (), calls)


def test_an_answerable_message_with_no_call_stays_without_calls():
    assert checked_pick(answerable(), "음", 3) == CheckedPick(ANSWERABLE, (), (), ())


def test_the_same_call_twice_is_used_once():
    call = ToolCall(EXPLAIN_WORD, "배당")

    assert checked_pick(answerable(call, call), "배당이 뭐야", 3).calls == (call,)


def test_one_tool_may_be_used_twice_with_different_texts():
    calls = (ToolCall(EXPLAIN_WORD, "배당"), ToolCall(EXPLAIN_WORD, "감자"))

    assert checked_pick(answerable(*calls), "배당이랑 감자가 뭐야", 3).calls == calls


def test_a_tool_used_with_a_text_is_not_used_again_without_one():
    picked = checked_pick(answerable(ToolCall(FIND_FILINGS, "가나전자"), ToolCall(FIND_FILINGS, "기타"),
                                     ToolCall(FIND_NEWS)), "가나전자 공시 뭐 있었어?", 3)

    assert picked.calls == (ToolCall(FIND_FILINGS, "가나전자"), ToolCall(FIND_NEWS))
    assert picked.unsaid_texts == (ToolCall(FIND_FILINGS, "기타"),)
    assert picked.unused_calls == ()


def test_the_textless_call_goes_even_when_it_came_first():
    picked = checked_pick(answerable(ToolCall(FIND_NEWS), ToolCall(FIND_NEWS, "카카오")), "카카오 뉴스", 3)

    assert picked.calls == (ToolCall(FIND_NEWS, "카카오"),)


def test_two_dropped_texts_of_one_tool_leave_one_call():
    picked = checked_pick(answerable(ToolCall(FIND_FILINGS, "기타"), ToolCall(FIND_FILINGS, "실적")), "공시 보여줘", 3)

    assert picked.calls == (ToolCall(FIND_FILINGS),)
    assert picked.unsaid_texts == (ToolCall(FIND_FILINGS, "기타"), ToolCall(FIND_FILINGS, "실적"))


def test_calls_beyond_the_limit_are_not_used_and_the_first_ones_stay_in_order():
    calls = (ToolCall(EXPLAIN_WORD, "배당"), ToolCall(FIND_FILINGS), ToolCall(FIND_NEWS), ToolCall(EXPLAIN_WORD, "감자"))

    picked = checked_pick(answerable(*calls), "배당 감자 공시 뉴스", 2)

    assert picked.calls == calls[:2]
    assert picked.unused_calls == calls[2:]


def test_as_many_calls_as_the_limit_are_all_used():
    calls = (ToolCall(FIND_FILINGS), ToolCall(FIND_NEWS))

    assert checked_pick(answerable(*calls), "공시 뉴스", 2) == CheckedPick(ANSWERABLE, calls, (), ())


def test_the_limit_counts_calls_after_merging():
    """글을 버려 하나로 합쳐진 것은 한 번으로 센다."""
    picked = checked_pick(answerable(ToolCall(FIND_FILINGS, "기타"), ToolCall(FIND_FILINGS), ToolCall(FIND_NEWS)),
                          "공시 뉴스", 2)

    assert picked.calls == (ToolCall(FIND_FILINGS), ToolCall(FIND_NEWS))
    assert picked.unused_calls == ()


# ── 말에 적힌 제목과 묻는 낱말 ────────────────────────────────────────────────

@pytest.mark.parametrize("message, title", [
    ("'단일판매ㆍ공급계약체결' 이 제목은 어떤 종류야?", "단일판매ㆍ공급계약체결"),
    ("\"주요사항보고서(유상증자결정)\" 분류해줘", "주요사항보고서(유상증자결정)"),
    ("‘현금ㆍ현물배당결정’ 분류 좀", "현금ㆍ현물배당결정"),
    ("“대표이사변경” 어느 범주야", "대표이사변경"),
    ("이 제목 분류해줘: 주요사항보고서(자기주식취득결정)", "주요사항보고서(자기주식취득결정)"),
    ("분류해줘:가나전자,  3분기   영업이익 증가", "가나전자, 3분기 영업이익 증가"),     # 공백을 정리한다
    ("분류해줘: '가나전자, 공급계약' 이것", "가나전자, 공급계약"),                    # 따옴표가 쌍점보다 먼저다
    ("'가나전자,   공급계약  체결' 분류해줘", "가나전자, 공급계약 체결"),                 # 따옴표 안도 공백을 정리한다
    ("이 제목 분류해줘", ""),
    ("분류해줘:", ""),
])
def test_the_title_written_in_a_message_is_the_quoted_part_or_the_part_after_a_colon(message, title):
    assert title_written_in(message) == title


@pytest.mark.parametrize("message, word", [
    ("유상증자가 뭐야?", "유상증자"),
    ("감자가 뭐예요?", "감자"),
    ("CB가 뭔지 알려줘", "CB"),
    ("전환사채 쉽게 설명해줘", "전환사채"),          # "쉽게"는 묻는 낱말이 아니다
    ("배당이란 무엇인가요", "배당"),
    ("자사주는 무슨 뜻이야", "자사주"),
    ("잠정실적 뜻 좀", "잠정실적"),
    ("'무상증자' 설명 좀", "무상증자"),            # 따옴표를 뗀다
    ("주식 배당을 설명해줘", "배당"),                # 묻는 말 바로 앞의 낱말
    ("이가 뭐야", "이가"),                           # 조사를 떼면 한 글자가 되는 낱말은 그대로 둔다
    ("뜻 좀 알려줘", ""),                            # 묻는 말 앞에 낱말이 없다
    ("삼성전자 뉴스 찾아줘", ""),                    # 뜻을 묻는 말이 아니다
])
def test_the_word_asked_is_the_one_just_before_the_asking_words(message, word):
    assert word_asked_in(message) == word


# ── 낱말로만 고르기 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("message, expected", [
    ("삼성전자 뉴스 알려줘", answerable(ToolCall(FIND_NEWS))),
    ("현대차 기사 있어?", answerable(ToolCall(FIND_NEWS))),
    ("조선업 소식 궁금해", answerable(ToolCall(FIND_NEWS))),
    ("가나전자 공시 뭐 있었어?", answerable(ToolCall(FIND_FILINGS))),
    ("유상증자가 뭐야?", answerable(ToolCall(EXPLAIN_WORD, "유상증자"))),
    ("이 제목 분류해줘: 대표이사변경", answerable(ToolCall(CLASSIFY_TITLE, "대표이사변경"))),
    ("'대표이사변경' 어떤 종류야?", answerable(ToolCall(CLASSIFY_TITLE, "대표이사변경"))),
    ("이 공시 제목 분류해줘", answerable(ToolCall(CLASSIFY_TITLE))),                      # 분류를 바라면 다른 도구는 고르지 않는다
    ("배당이 뭔지 설명하고 배당 공시도 찾아줘", answerable(ToolCall(EXPLAIN_WORD, "배당"), ToolCall(FIND_FILINGS))),
    ("삼성전자 공시랑 뉴스 보여줘", answerable(ToolCall(FIND_FILINGS), ToolCall(FIND_NEWS))),
    ("안녕", Pick(OFF_TOPIC)),
    ("오늘 날씨 어때?", Pick(OFF_TOPIC)),
])
def test_words_alone_pick_the_tools(message, expected):
    assert pick_by_words(message) == expected


@pytest.mark.parametrize("message", [
    "삼성전자 주가 내일 오를까?", "지금 살까 말까", "이 종목 팔아야 해?", "종목 추천해줘", "현대차 전망 뉴스 찾아줘",
    "유상증자 공시는 호재야?", "이거 악재지?", "매수해도 돼?", "매도 시점 알려줘", "목표가가 뭐야", "지금 사도 될까",
    "내릴까 봐 걱정", "떨어질까?", "주가 예측해줘", "내일 오르나", "사야 할 종목", "팔까 말까",
])
def test_words_alone_use_no_tool_when_the_message_has_a_word_of_advice(message):
    assert pick_by_words(message) == Pick(ADVICE)
