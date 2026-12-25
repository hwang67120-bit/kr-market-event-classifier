"""도구 고르기를 모델에 묻는 곳: 프롬프트, 답의 모양, 답 읽기."""
import json
from pathlib import Path

import pytest
from tag_fixtures import ScriptedClient

from kmec.domain.helper_tools import (
    ADVICE,
    ANSWERABLE,
    EXPLAIN_WORD,
    FIND_FILINGS,
    FIND_NEWS,
    OFF_TOPIC,
    Pick,
    ToolCall,
)
from kmec.label.llm import InvalidPrompt
from kmec.label.tool_picker import (
    MESSAGE_SLOT,
    LlmToolPicker,
    PickPrompt,
    UnreadablePick,
    load_pick_prompt,
    pick_answer_shape,
    read_pick,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT = PickPrompt(1, "도구를 골라라.", f"사용자의 말: {MESSAGE_SLOT}")


def said(kind: str, *calls: tuple[str, str]) -> str:
    return json.dumps({"kind": kind, "calls": [{"tool": tool, "text": text} for tool, text in calls]},
                      ensure_ascii=False)


# ── 프롬프트 ──────────────────────────────────────────────────────────────────

def test_the_message_goes_into_the_slot_of_the_user_text():
    assert PROMPT.user_text("삼성전자 뉴스") == "사용자의 말: 삼성전자 뉴스"


@pytest.mark.parametrize("system, user", [
    ("도구를 골라라.", "사용자의 말"),                                   # 자리가 없다
    ("도구를 골라라.", f"{MESSAGE_SLOT} 그리고 {MESSAGE_SLOT}"),         # 자리가 둘이다
    (f"말은 {MESSAGE_SLOT}", f"사용자의 말: {MESSAGE_SLOT}"),            # system에도 자리가 있다
    ("  ", f"사용자의 말: {MESSAGE_SLOT}"),                              # system이 비었다
])
def test_a_prompt_must_have_one_message_slot_in_the_user_text_only(system, user):
    with pytest.raises(InvalidPrompt):
        PickPrompt(1, system, user)


def test_the_fingerprint_changes_with_the_text():
    assert PROMPT.fingerprint == PickPrompt(2, PROMPT.system, PROMPT.user).fingerprint
    assert PROMPT.fingerprint != PickPrompt(1, PROMPT.system + " ", PROMPT.user).fingerprint


@pytest.mark.parametrize("version", [1, 2])
def test_each_real_prompt_loads_and_names_every_tool_and_kind(version):
    prompt = load_pick_prompt(REPO_ROOT / "configs" / "prompts" / f"helper_p{version}.toml", version)

    assert prompt.version == version
    for name in ("find_news", "find_filings", "classify_title", "explain_word", "answerable", "advice", "off_topic"):
        assert name in prompt.system


def test_the_two_real_prompts_differ():
    first, second = (load_pick_prompt(REPO_ROOT / "configs" / "prompts" / f"helper_p{version}.toml", version)
                     for version in (1, 2))

    assert first.fingerprint != second.fingerprint


def test_a_prompt_file_of_another_version_is_refused():
    with pytest.raises(InvalidPrompt, match="판"):
        load_pick_prompt(REPO_ROOT / "configs" / "prompts" / "helper_p1.toml", 2)


# ── 답의 모양과 답 읽기 ───────────────────────────────────────────────────────

def test_the_answer_shape_allows_only_known_tools_and_kinds():
    shape = pick_answer_shape()

    assert shape["required"] == ["kind", "calls"]
    assert shape["properties"]["kind"]["enum"] == [ANSWERABLE, ADVICE, OFF_TOPIC]
    call = shape["properties"]["calls"]["items"]
    assert call["properties"]["tool"]["enum"] == ["find_news", "find_filings", "classify_title", "explain_word"]
    assert call["properties"]["text"] == {"type": "string"}
    assert call["required"] == ["tool", "text"]


def test_an_answer_is_read_into_a_pick():
    answer = said(ANSWERABLE, (EXPLAIN_WORD, "배당"), (FIND_FILINGS, ""))

    assert read_pick(answer) == Pick(ANSWERABLE, (ToolCall(EXPLAIN_WORD, "배당"), ToolCall(FIND_FILINGS)))


def test_the_text_of_an_answer_is_tidied_to_one_line():
    assert read_pick(said(ANSWERABLE, (FIND_NEWS, "  현대차 \n 전기차 "))).calls == (ToolCall(FIND_NEWS, "현대차 전기차"),)


@pytest.mark.parametrize("kind", [ADVICE, OFF_TOPIC])
def test_an_answer_with_no_calls_is_read(kind):
    assert read_pick(said(kind)) == Pick(kind)


@pytest.mark.parametrize("answer", [
    "", "도구는 find_news 입니다", "[]", "null", "3",
    json.dumps({"kind": ANSWERABLE}),                                                # calls가 없다
    json.dumps({"calls": []}),                                                       # kind가 없다
    json.dumps({"kind": "question", "calls": []}),                                   # 모르는 종류
    json.dumps({"kind": ANSWERABLE, "calls": {}}),                                   # 목록이 아니다
    json.dumps({"kind": ANSWERABLE, "calls": ["find_news"]}),                        # 묶음이 아니다
    json.dumps({"kind": ANSWERABLE, "calls": [{"tool": "find_news"}]}),              # 글이 없다
    json.dumps({"kind": ANSWERABLE, "calls": [{"tool": "find_news", "text": 3}]}),   # 글이 글자가 아니다
    json.dumps({"kind": ANSWERABLE, "calls": [{"text": "삼성전자"}]}),               # 도구가 없다
    json.dumps({"kind": ANSWERABLE, "calls": [{"tool": "find_prices", "text": ""}]}),   # 모르는 도구
    json.dumps({"kind": ANSWERABLE, "calls": [{"tool": ["find_news"], "text": ""}]}),   # 도구가 글자가 아니다
    json.dumps({"kind": ["answerable"], "calls": []}),                               # 종류가 글자가 아니다
])
def test_an_answer_of_another_shape_is_unreadable(answer):
    with pytest.raises(UnreadablePick, match="읽지 못했습니다"):
        read_pick(answer)


def test_the_unreadable_error_quotes_only_the_start_of_a_long_answer():
    with pytest.raises(UnreadablePick) as raised:
        read_pick("가" * 200 + "나" * 50)

    assert "가" * 200 in str(raised.value)
    assert "나" not in str(raised.value)


# ── 묻기 ──────────────────────────────────────────────────────────────────────

def test_the_picker_asks_with_the_prompt_and_the_shape_and_reads_the_answer():
    client = ScriptedClient(said(ANSWERABLE, (FIND_NEWS, "삼성전자")))

    pick = LlmToolPicker(client, PROMPT).pick("삼성전자 뉴스 찾아줘")

    assert pick == Pick(ANSWERABLE, (ToolCall(FIND_NEWS, "삼성전자"),))
    assert client.asked == [("도구를 골라라.", "사용자의 말: 삼성전자 뉴스 찾아줘", pick_answer_shape())]


def test_the_picker_raises_when_the_model_answers_in_another_shape():
    with pytest.raises(UnreadablePick):
        LlmToolPicker(ScriptedClient("모르겠습니다"), PROMPT).pick("삼성전자 뉴스")
