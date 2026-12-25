"""공시·뉴스 도우미: 고른 도구를 쓰고, 한 일과 결과를 돌려주는지. 막아 두는 규칙을 지키는지.

인터넷을 쓰지 않는다. 도구 고르기는 정해 둔 답을 주는 가짜가 하고, 네이버는 가짜 네이버가 대신한다.
아래 회사, 제목, 주소는 모두 지어낸 것이다.
"""
import hashlib
import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from fake_dart import API_KEY, FakeDart, corp_code_file, item
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url
from fake_naver import CLIENT_ID, CLIENT_SECRET, SEOUL, FakeNaver, article

from kmec.collect.dart import DartClient
from kmec.collect.http import RequestBudget, Throttle
from kmec.collect.news import NaverNewsClient
from kmec.domain.categories import load_categories
from kmec.domain.corp_codes import ListedCompany
from kmec.domain.document import Document, news_doc_id
from kmec.domain.helper_tools import (
    ADVICE,
    ANSWERABLE,
    CLASSIFY_TITLE,
    EXPLAIN_WORD,
    FIND_FILINGS,
    FIND_NEWS,
    OFF_TOPIC,
    CheckedPick,
    Pick,
    ToolCall,
)
from kmec.domain.settings import load_settings
from kmec.label.ollama_client import LlmUnavailable
from kmec.label.rules import load_rules
from kmec.label.tool_picker import UnreadablePick
from kmec.pipelines import helper as helper_pipeline
from kmec.pipelines.filings_cycle import DEMO, plan_job, run_steps
from kmec.pipelines.fresh_filings import FreshFilings
from kmec.pipelines.helper import (
    ANSWERED,
    CAN_DO_TEXT,
    DEMO_DATA,
    FIXED_TEXTS,
    MAX_MESSAGE_CHARS,
    MODEL_FAILED,
    NOT_ANSWERED,
    NOT_UNDERSTOOD,
    InvalidMessage,
    answer_lines,
    checked_message,
    fresh_filings_or_reason,
    heard_lines,
    open_fresh_filings,
    open_helper,
)
from kmec.store.db import add_document, connect

REPO_ROOT = Path(__file__).resolve().parents[2]
TODAY = date(2026, 12, 10)      # 견본 공시는 2026-12-07부터 있다
NOON = datetime(2026, 12, 10, 12, 0, tzinfo=SEOUL)


class FixedPicker:
    """정해 둔 것을 고르는 가짜. 받은 말을 적어 둔다."""

    def __init__(self, pick: Pick | Exception):
        self.outcome = pick
        self.asked: list[str] = []

    def pick(self, message: str) -> Pick:
        self.asked.append(message)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. Ollama는 꺼져 있는 것으로 둔다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    (tmp_path / "repo" / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\nattempts = 1\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    for name in ("NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


def helper_picking(settings, *calls: ToolCall, kind: str = ANSWERABLE, fresh_news=None, fresh_filings=None,
                   no_fresh_filings_reason: str = "", demo: bool = False):
    helper = open_helper(settings.for_demo() if demo else settings, fresh_news=fresh_news,
                         fresh_filings=fresh_filings, no_fresh_filings_reason=no_fresh_filings_reason,
                         dataset_name=DEMO_DATA if demo else helper_pipeline.REAL_DATA)
    helper.picker = FixedPicker(Pick(kind, calls))
    return helper


def with_demo_filings(settings) -> None:
    """견본 공시 38건을 받아 정제하고 규칙 라벨을 붙인다."""
    run_steps(plan_job(settings, DEMO, None, None))


def store_news(settings, *titles: str) -> None:
    """실제 자료 자리(임시 저장소 안)에 삼성전자 뉴스를 넣는다. 뒤에 적은 제목일수록 날짜가 늦다."""
    conn = connect(settings.db_file)
    for number, title in enumerate(titles):
        address = f"https://news.example.invalid/{number}"
        add_document(conn, Document(news_doc_id("005930", address), "news", "005930", "삼성전자", title,
                                    date(2026, 12, 1 + number)), raw_key=f"005930:{address}")
    conn.close()


def naver(articles_by_words: dict[str, list[dict]], limit: int = 5):
    fake = FakeNaver(articles_by_words)
    client = NaverNewsClient(CLIENT_ID, CLIENT_SECRET, throttle=Throttle(0), budget=RequestBudget(limit),
                             fetch=fake, sleep=lambda seconds: None)
    return client, fake


def files_under(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


# ── 말 다듬기 ─────────────────────────────────────────────────────────────────

def test_a_message_is_tidied_to_one_line():
    assert checked_message("  삼성전자 \n 뉴스\t찾아줘 ") == "삼성전자 뉴스 찾아줘"


@pytest.mark.parametrize("written", ["", "   ", "\n\t"])
def test_an_empty_message_is_refused(written):
    with pytest.raises(InvalidMessage, match="적어 주세요"):
        checked_message(written)


def test_the_longest_message_is_taken_and_one_letter_more_is_refused():
    assert checked_message("가" * MAX_MESSAGE_CHARS) == "가" * MAX_MESSAGE_CHARS
    with pytest.raises(InvalidMessage, match=f"{MAX_MESSAGE_CHARS}자까지입니다 \\(적은 말: {MAX_MESSAGE_CHARS + 1}자\\)"):
        checked_message("가" * (MAX_MESSAGE_CHARS + 1))


def test_the_length_is_counted_after_tidying():
    assert len(checked_message("가" * MAX_MESSAGE_CHARS + "   ")) == MAX_MESSAGE_CHARS


def test_a_refused_message_is_not_sent_to_the_picker(settings):
    helper = helper_picking(settings)

    with pytest.raises(InvalidMessage):
        helper.answer("  ", TODAY)

    assert helper.picker.asked == []


def test_the_picker_gets_the_tidied_message(settings):
    helper = helper_picking(settings, kind=OFF_TOPIC)

    helper.answer(" 안녕  하세요 ", TODAY)

    assert helper.picker.asked == ["안녕 하세요"]


# ── 알아들은 것을 적은 줄 ─────────────────────────────────────────────────────

def test_heard_lines_name_the_tools_and_their_texts():
    checked = CheckedPick(ANSWERABLE, (ToolCall(EXPLAIN_WORD, "배당"), ToolCall(FIND_FILINGS)), (), ())

    assert heard_lines(checked, 3) == ("고른 도구: 쉬운 설명(배당), 공시 찾기",)


def test_heard_lines_say_what_was_dropped_and_why():
    checked = CheckedPick(ANSWERABLE, (ToolCall(FIND_FILINGS),), (ToolCall(FIND_FILINGS, "기타"),),
                          (ToolCall(FIND_NEWS, "삼성전자"),))

    assert heard_lines(checked, 1) == (
        "고른 도구: 공시 찾기",
        "버린 글: 공시 찾기에 넘기려던 \"기타\". 말에 없는 글이라 쓰지 않았습니다.",
        "쓰지 않은 도구: 뉴스 찾기(삼성전자). 말 하나에 도구는 1개까지라 쓰지 않았습니다.",
    )


def test_heard_lines_of_a_message_that_gets_no_tool():
    checked = CheckedPick(ADVICE, (), (), (ToolCall(FIND_NEWS, "삼성전자"),))

    assert heard_lines(checked, 3) == ("고른 도구: 없음",
                                       "쓰지 않은 도구: 뉴스 찾기(삼성전자). 도구를 쓰지 않는 말이라 쓰지 않았습니다.")


# ── 도구를 쓰지 않는 말 ───────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", [ADVICE, OFF_TOPIC])
def test_a_message_that_is_not_answerable_gets_the_fixed_text_and_no_tool(settings, repo, kind):
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), ToolCall(EXPLAIN_WORD, "주가"), kind=kind)

    answer = helper.answer("삼성전자 주식 어떻게 생각해?", TODAY)

    assert (answer.kind, answer.text, answer.tools) == (kind, FIXED_TEXTS[kind], ())
    assert answer.heard[0] == "고른 도구: 없음"
    assert "도구를 쓰지 않는 말이라" in answer.heard[1]
    assert not (repo / "data").exists()                    # 자료를 열지도 만들지도 않았다


# ── 조언을 묻는 문구가 든 말은 모델에 묻지 않고 막는다 ────────────────────────

@pytest.mark.parametrize("message, phrase", [
    ("삼성전자 주가 오를까?", "오를까"), ("이 공시 호재야?", "호재"), ("지금  사도   돼?", "사도 돼"),
    ("종목추천 해줘", "추천"), ("삼성전자 뉴스 찾아주고 전망 어때", "전망 어때"),
])
def test_a_message_with_an_advice_phrase_is_refused_before_the_model_is_asked(settings, repo, message, phrase):
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "삼성전자"))     # 모델은 도구를 골랐을 말이다

    answer = helper.answer(message, TODAY)

    assert (answer.kind, answer.text, answer.tools) == (ADVICE, FIXED_TEXTS[ADVICE], ())
    assert answer.heard == (f'조언을 묻는 말로 보았습니다: "{phrase}"이(가) 들어 있습니다. 모델에 묻지 않았습니다.',)
    assert helper.picker.asked == []
    assert not (repo / "data").exists()


@pytest.mark.parametrize("message", [
    "호재가 뭐야?",                                  # 낱말의 뜻을 묻는 말
    "'가나전자, 호재 만발' 이 제목 분류해줘",          # 문구가 따옴표 안의 제목에만 있다
    "삼성전자는 어떤 회사야?",                       # "사야"가 낱말 첫머리가 아니다
    "반도체 전망 기사 찾아줘",
])
def test_a_message_that_only_looks_like_advice_goes_to_the_model(settings, message):
    helper = helper_picking(settings, kind=OFF_TOPIC)

    helper.answer(message, TODAY)

    assert helper.picker.asked == [message]


def test_the_fixed_texts_refuse_plainly_and_say_what_can_be_done():
    assert FIXED_TEXTS[ADVICE].startswith("주가가 오를지 내릴지, 사고팔지, 좋은 소식인지 나쁜 소식인지는 답하지 않습니다.")
    assert all(text.endswith(CAN_DO_TEXT) for text in FIXED_TEXTS.values())
    assert set(FIXED_TEXTS) == {ADVICE, OFF_TOPIC, NOT_UNDERSTOOD}


def test_an_answerable_message_with_no_tool_is_not_understood(settings):
    answer = helper_picking(settings).answer("음 그게", TODAY)

    assert (answer.kind, answer.text, answer.tools, answer.heard) == \
        (NOT_UNDERSTOOD, FIXED_TEXTS[NOT_UNDERSTOOD], (), ("고른 도구: 없음",))


@pytest.mark.parametrize("error", [LlmUnavailable("Ollama에 닿지 못했습니다"), UnreadablePick("모델의 답을 읽지 못했습니다")])
def test_a_model_problem_becomes_an_answer_that_says_so(settings, error):
    helper = open_helper(settings)
    helper.picker = FixedPicker(error)

    answer = helper.answer("삼성전자 뉴스", TODAY)

    assert (answer.kind, answer.heard, answer.tools) == (MODEL_FAILED, (), ())
    assert answer.text == f"도구를 고르지 못했습니다: {error}"


def test_ollama_that_is_off_becomes_an_answer_that_says_so(settings):
    answer = open_helper(settings).answer("삼성전자 뉴스", TODAY)

    assert answer.kind == MODEL_FAILED
    assert answer.text.startswith("도구를 고르지 못했습니다: Ollama에 닿지 못했습니다")


def test_the_helper_asks_the_model_with_the_helper_token_limit(settings):
    picker = open_helper(settings).picker

    assert picker.client.client.max_output_tokens == settings.helper.max_output_tokens == 200
    assert picker.prompt.version == settings.helper.prompt_version


# ── 쉬운 설명 ─────────────────────────────────────────────────────────────────

def test_a_word_is_explained_from_the_dictionary(settings):
    answer = helper_picking(settings, ToolCall(EXPLAIN_WORD, "유상증자")).answer("유상증자가 뭐야?", TODAY)

    tool = answer.tools[0]
    assert answer.kind == ANSWERABLE and answer.text == ""
    assert tool.lookup.category.key == "financing"
    assert tool.did[0] == "쉬운 설명 사전에서 \"유상증자\"을(를) 찾았습니다. 설명은 모델이 쓰지 않습니다."
    assert tool.did[1].startswith("이 낱말은 범주 \"증자·감자·사채\"의 이름이나 쉬운 설명에 나옵니다.")
    assert (tool.rows, tool.classified) == ((), None)


def test_a_word_that_is_not_in_the_dictionary_gets_no_explanation(settings):
    answer = helper_picking(settings, ToolCall(EXPLAIN_WORD, "양자컴퓨터")).answer("양자컴퓨터가 뭐야?", TODAY)

    tool = answer.tools[0]
    assert tool.lookup.explanation is None
    assert tool.did[1].startswith("쉬운 설명 사전에 없는 말입니다. 뜻을 지어내어 답하지 않습니다.")


def test_a_word_that_cannot_be_looked_up_says_why(settings):
    answer = helper_picking(settings, ToolCall(EXPLAIN_WORD, "가")).answer("가 뭐야?", TODAY)

    assert answer.tools[0].lookup is None
    assert answer.tools[0].did == ("찾지 못했습니다: 찾을 말이 너무 짧습니다: '가'. 2자부터 받습니다",)


def test_explaining_without_a_word_asks_for_one(settings):
    answer = helper_picking(settings, ToolCall(EXPLAIN_WORD)).answer("그게 뭐야?", TODAY)

    assert answer.tools[0].did == ("어느 낱말을 물으시는지 알아듣지 못했습니다. 낱말 하나를 적어 주세요.",)
    assert answer.tools[0].lookup is None


# ── 제목 분류 ─────────────────────────────────────────────────────────────────

def test_a_title_is_classified_by_the_rules_even_when_ollama_is_off(settings):
    helper = helper_picking(settings, ToolCall(CLASSIFY_TITLE, "현금ㆍ현물배당결정"))

    tool = helper.answer("'현금ㆍ현물배당결정' 분류해줘", TODAY).tools[0]

    assert tool.classified.title == "현금ㆍ현물배당결정"
    assert tool.classified.by_rule.category == "shareholder_return"
    assert tool.classified.by_llm is None and tool.classified.llm_stop_reason
    assert tool.did == ("적어 주신 제목 \"현금ㆍ현물배당결정\"을(를) 규칙과 모델이 따로 분류했습니다. 저장하지 않았습니다.",)


def test_both_sides_classify_when_ollama_answers(repo):
    server = FakeLlmServer().start()
    try:
        (repo / "configs" / "local.toml").write_text(server.settings_text(), encoding="utf-8")
        server.chat_replies += [chat_reply(json.dumps({"category": "shareholder_return"}))]
        helper = helper_picking(load_settings(repo / "configs"), ToolCall(CLASSIFY_TITLE, "현금ㆍ현물배당결정"))

        tool = helper.answer("'현금ㆍ현물배당결정' 분류해줘", TODAY).tools[0]
    finally:
        server.stop()

    assert tool.classified.sides_agree is True
    assert tool.did[1] == "규칙과 LLM의 범주가 같습니다 (배당·자사주)"


def test_classifying_without_a_title_asks_for_one(settings):
    answer = helper_picking(settings, ToolCall(CLASSIFY_TITLE)).answer("이 제목 분류해줘", TODAY)

    assert answer.tools[0].did == ("분류할 제목을 알아듣지 못했습니다. 제목을 따옴표 안에 적어 주세요.",)
    assert answer.tools[0].classified is None


# ── 공시 찾기 ─────────────────────────────────────────────────────────────────

def test_filings_of_a_company_are_found_in_the_stored_data(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "가나전자"), demo=True)

    tool = helper.answer("가나전자 공시 보여줘", TODAY).tools[0]

    assert tool.did[0] == "저장된 공시에서 찾았습니다."
    assert tool.did[1] == "자료: 견본 자료 / 조건: 회사 가나전자"
    assert tool.rows and {row.company for row in tool.rows} == {"가나전자"}
    assert all(row.classification is not None for row in tool.rows)


def test_the_day_and_the_kind_of_event_are_read_from_the_words_of_the_message(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), demo=True)

    tool = helper.answer("12월 7일 배당 공시 있어?", TODAY).tools[0]

    assert tool.did[1] == "자료: 견본 자료 / 조건: 날짜 2026-12-07~2026-12-07, 범주 배당·자사주"
    assert [(row.company, row.document.title) for row in tool.rows] == [("카타물산", "현금ㆍ현물배당결정")]


def test_a_kind_of_event_handed_over_as_a_company_is_not_used_as_one(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "배당"), demo=True)

    answer = helper.answer("12월 7일 배당 공시 있어?", TODAY)

    assert answer.heard == ("고른 도구: 공시 찾기", "버린 글: 공시 찾기에 넘기려던 \"배당\". 회사 이름이 아니라 "
                            "날짜나 사건의 종류 같은 조건이라, 회사 조건으로 쓰지 않았습니다.")
    tool = answer.tools[0]
    assert tool.call == ToolCall(FIND_FILINGS)
    assert tool.did[1] == "자료: 견본 자료 / 조건: 날짜 2026-12-07~2026-12-07, 범주 배당·자사주"
    assert len(tool.rows) == 1


@pytest.mark.parametrize("text", ["12월 7일", "어제", "12월 7일 배당"])
def test_date_words_handed_over_as_a_company_are_not_used_as_one(settings, text):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, text), demo=True)

    answer = helper.answer("12월 7일 어제 배당 공시 있어?", date(2026, 12, 8))

    assert f"넘기려던 \"{text}\"" in answer.heard[1]
    assert "회사" not in answer.tools[0].did[1].split("조건: ")[1]


def test_two_calls_that_handed_over_only_conditions_become_one_search(settings):
    """브라우저에서 본 것: 모델이 공시 찾기를 두 번 고르고 사건의 종류와 날짜를 회사 자리에 넘겼다."""
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "배당"), ToolCall(FIND_FILINGS, "12월 7일"), demo=True)

    answer = helper.answer("12월 7일 배당 공시 있어?", TODAY)

    assert len(answer.tools) == 1 and len(answer.tools[0].rows) == 1
    assert answer.heard[0] == "고른 도구: 공시 찾기" and len(answer.heard) == 3


def test_the_same_dropped_text_is_reported_once(settings):
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "배당"), ToolCall(FIND_FILINGS, "배당"))

    answer = helper.answer("어제 나온 배당 공시 있어?", TODAY)

    assert len(answer.heard) == 2 and len(answer.tools) == 1


def test_a_condition_handed_over_beside_a_company_does_not_widen_the_search(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "가나전자"), ToolCall(FIND_FILINGS, "배당"), demo=True)

    answer = helper.answer("가나전자 배당 공시 있어?", TODAY)

    assert [tool.call for tool in answer.tools] == [ToolCall(FIND_FILINGS, "가나전자")]


def test_the_texts_of_a_message_that_gets_no_tool_are_left_as_they_were(settings):
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "배당"), kind=ADVICE)

    answer = helper.answer("배당 공시 사면 어때?", TODAY)

    assert answer.heard == ("고른 도구: 없음", "쓰지 않은 도구: 공시 찾기(배당). 도구를 쓰지 않는 말이라 쓰지 않았습니다.")


def test_a_company_whose_name_holds_an_event_word_is_still_a_company(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "배당전자"), demo=True)

    tool = helper.answer("배당전자 공시", TODAY).tools[0]

    assert "조건: 회사 배당전자" in tool.did[1]


def test_a_listed_stock_named_in_the_message_is_the_company_when_no_text_came(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), demo=True)

    tool = helper.answer("삼성전자 공시 보여줘", TODAY).tools[0]

    assert tool.did[1] == "자료: 견본 자료 / 조건: 회사 삼성전자"
    assert tool.rows == ()


def test_the_company_handed_over_comes_before_a_stock_named_in_the_message(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "가나전자"), demo=True)

    tool = helper.answer("삼성전자 말고 가나전자 공시 보여줘", TODAY).tools[0]

    assert tool.did[1] == "자료: 견본 자료 / 조건: 회사 가나전자"
    assert tool.rows


def test_only_so_many_filings_are_shown(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), demo=True)

    tool = helper.answer("공시 보여줘", TODAY).tools[0]

    assert len(tool.rows) == settings.helper.rows_shown == 10
    assert "조건에 모두 맞는 것 38건 (보여 주는 것 10건)" in tool.did[-1]


def test_no_stored_filings_is_said_and_nothing_is_created(settings, repo):
    tool = helper_picking(settings, ToolCall(FIND_FILINGS)).answer("공시 보여줘", TODAY).tools[0]

    assert tool.did[-1] == "저장된 공시가 없습니다."
    assert not (repo / "data").exists()


# ── 뉴스 찾기: 저장된 자료 ────────────────────────────────────────────────────

def test_stored_news_of_a_named_stock_are_found(settings):
    store_news(settings, "삼성전자, 새 공장 착공", "삼성전자, 분기 실적 발표")
    before = files_under(settings.data_dir)
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "삼성전자"))

    tool = helper.answer("삼성전자 뉴스 찾아줘", TODAY).tools[0]

    assert tool.did[0] == "자료: 실제 자료 / 조건: 종목 삼성전자"
    assert [row.document.title for row in tool.rows] == ["삼성전자, 분기 실적 발표", "삼성전자, 새 공장 착공"]
    assert files_under(settings.data_dir) == before          # 읽기만 했다


def test_stored_news_are_not_searched_without_a_condition(settings, repo):
    tool = helper_picking(settings, ToolCall(FIND_NEWS, "고양이")).answer("고양이 뉴스", TODAY).tools[0]

    assert len(tool.did) == 1 and "말에서 찾지 못했습니다. 뉴스를 살피지 않았습니다." in tool.did[0]
    assert tool.rows == ()
    assert not (repo / "data").exists()


# ── 뉴스 찾기: 새로 받아 찾기 ─────────────────────────────────────────────────

def test_fresh_news_are_fetched_with_the_handed_words_and_not_stored(settings, repo):
    client, fake = naver({"고양이": [article(1, NOON, "고양이 <b>사료</b> 호조"),
                                    article(2, NOON - timedelta(hours=1), "고양이 용품 인력난")]})
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "고양이"), fresh_news=client)

    tool = helper.answer("고양이 뉴스 찾아줘", TODAY).tools[0]

    assert [call["query"] for call in fake.calls] == ["고양이"]
    assert tool.did == (
        "네이버 뉴스 검색에 \"고양이\"(으)로 한 번 물어, 새 기사부터 2건을 받았습니다. 받은 것은 저장하지 않았습니다.",
        "조건에 맞는 제목은 2건입니다 (같은 제목은 한 번만 셈. 보여 주는 것 2건).",
    )
    assert [row.document.title for row in tool.rows] == ["고양이 사료 호조", "고양이 용품 인력난"]
    assert not (repo / "data").exists()                       # 받은 것을 어디에도 두지 않았다


def test_fresh_news_of_a_listed_stock_keep_only_titles_naming_it(settings):
    client, fake = naver({"삼성전자": [article(1, NOON, "삼성전자, 새 공장 착공"), article(2, NOON, "반도체 업계 훈풍")]})
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "삼성전자"), fresh_news=client)

    tool = helper.answer("삼성전자 뉴스 찾아줘", TODAY).tools[0]

    assert tool.did[1] == "제목이 삼성전자을(를) 이름으로 부르는 기사만 남겼습니다: 1건."
    assert [(row.company, row.document.title) for row in tool.rows] == [("삼성전자", "삼성전자, 새 공장 착공")]


def test_without_handed_words_the_search_word_of_the_named_stock_is_used(settings):
    client, fake = naver({"현대차": [article(1, NOON, "현대차, 새 전기차 공개")]})
    helper = helper_picking(settings, ToolCall(FIND_NEWS), fresh_news=client)

    tool = helper.answer("현대차 뉴스", TODAY).tools[0]

    assert [call["query"] for call in fake.calls] == ["현대차"]
    assert [row.company for row in tool.rows] == ["현대자동차"]


def test_fresh_news_say_which_days_were_kept_and_which_conditions_were_not_used(settings):
    client, _ = naver({"삼성전자 수주": [article(1, NOON, "삼성전자, 대형 수주"),
                                        article(2, NOON - timedelta(days=1), "삼성전자, 어제의 수주"),
                                        article(3, NOON - timedelta(days=2), "삼성전자, 그제의 수주")]})
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "삼성전자 수주"), fresh_news=client)

    tool = helper.answer("어제 삼성전자 수주 뉴스", TODAY).tools[0]

    assert "날짜가 2026-12-09인 기사만 남겼습니다." in tool.did
    assert not any("닿지 못했습니다" in line for line in tool.did)         # 받은 것이 그 날짜까지 닿았다
    assert "새로 받은 기사에는 사건의 종류가 붙어 있지 않아, 그 조건으로는 거르지 않았습니다." in tool.did
    assert [row.document.title for row in tool.rows] == ["삼성전자, 어제의 수주"]


def test_fresh_news_say_that_tags_are_not_used_as_a_condition(settings):
    client, _ = naver({"조선업": [article(1, NOON, "조선업 수주 호조")]})
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "조선업"), fresh_news=client)

    tool = helper.answer("조선업 뉴스 찾아줘", TODAY).tools[0]

    assert tool.did[1] == "새로 받은 기사에는 태그가 붙어 있지 않아, 그 조건으로는 거르지 않았습니다."
    assert len(tool.rows) == 1


def test_fresh_news_say_when_the_page_did_not_reach_the_day(settings):
    articles = [article(n, NOON - timedelta(minutes=n), f"삼성전자 소식 {n}") for n in range(1, 151)]
    client, _ = naver({"삼성전자": articles})
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "삼성전자"), fresh_news=client)

    tool = helper.answer("12월 1일 삼성전자 뉴스", TODAY).tools[0]

    assert any(line.startswith("받은 기사가 그 날짜까지 닿지 못했습니다.") for line in tool.did)
    assert tool.rows == ()


def test_when_the_request_limit_is_spent_it_says_so_and_looks_in_the_stored_data(settings):
    store_news(settings, "삼성전자, 새 공장 착공")
    client, fake = naver({"삼성전자": [article(1, NOON, "삼성전자, 오늘의 소식")]}, limit=0)
    helper = helper_picking(settings, ToolCall(FIND_NEWS, "삼성전자"), fresh_news=client)

    tool = helper.answer("삼성전자 뉴스", TODAY).tools[0]

    assert fake.calls == []
    assert tool.did[0].startswith("새로 받지 못했습니다 (RequestBudgetSpent: 요청 0번으로 요청 수 상한(0)에 닿았습니다).")
    assert tool.did[0].endswith("저장된 자료에서 찾습니다.")
    assert [row.document.title for row in tool.rows] == ["삼성전자, 새 공장 착공"]


def test_without_any_search_words_nothing_is_fetched(settings):
    client, fake = naver({})
    helper = helper_picking(settings, ToolCall(FIND_NEWS), fresh_news=client)

    tool = helper.answer("뉴스 보여줘", TODAY).tools[0]

    assert fake.calls == []
    assert tool.did[0].startswith("네이버에 물을 말(종목 이름이나 주제 낱말)을 알아듣지 못해 새로 받지 않았습니다.")


# ── 도구 여럿, 보여 주기, 명령 ────────────────────────────────────────────────

def test_two_tools_are_used_in_the_order_they_were_picked(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(EXPLAIN_WORD, "배당"), ToolCall(FIND_FILINGS), demo=True)

    answer = helper.answer("배당이 뭔지 알려주고 12월 7일 배당 공시도 찾아줘", TODAY)

    assert [tool.call.tool for tool in answer.tools] == [EXPLAIN_WORD, FIND_FILINGS]
    assert answer.heard == ("고른 도구: 쉬운 설명(배당), 공시 찾기",)
    assert answer.tools[0].lookup.category.key == "shareholder_return" and len(answer.tools[1].rows) == 1


def test_a_text_that_was_not_said_is_dropped_and_reported(settings):
    with_demo_filings(settings)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "기타"), demo=True)

    answer = helper.answer("공시 보여줘", TODAY)

    assert answer.heard[1] == "버린 글: 공시 찾기에 넘기려던 \"기타\". 말에 없는 글이라 쓰지 않았습니다."
    assert answer.tools[0].did[1] == "자료: 견본 자료 / 조건: 없음 (모든 공시)"


def test_no_more_tools_than_the_limit_are_used(settings):
    calls = (ToolCall(EXPLAIN_WORD, "배당"), ToolCall(EXPLAIN_WORD, "감자"), ToolCall(EXPLAIN_WORD, "실적"),
             ToolCall(EXPLAIN_WORD, "합병"))

    answer = helper_picking(settings, *calls).answer("배당 감자 실적 합병 설명해줘", TODAY)

    assert len(answer.tools) == settings.helper.max_tool_calls == 3
    assert "말 하나에 도구는 3개까지라" in answer.heard[1]


def test_the_lines_of_an_answer_show_the_message_what_was_heard_and_each_tool(settings):
    helper = helper_picking(settings, ToolCall(EXPLAIN_WORD, "유상증자"))

    lines = answer_lines(helper.answer("유상증자가 뭐야?", TODAY), helper)

    assert lines[:4] == ["말: 유상증자가 뭐야?", "알아들은 것: 고른 도구: 쉬운 설명(유상증자)", "■ 쉬운 설명(유상증자)",
                         "  한 일: 쉬운 설명 사전에서 \"유상증자\"을(를) 찾았습니다. 설명은 모델이 쓰지 않습니다."]
    assert "  범주: 증자·감자·사채 (financing)" in lines
    assert lines[-1] == helper_pipeline.word_tool.REWRITTEN_NOTE


def test_the_lines_of_a_refusal_show_the_fixed_text(settings):
    helper = helper_picking(settings, kind=ADVICE)

    lines = answer_lines(helper.answer("어떨까?", TODAY), helper)

    assert lines == ["말: 어떨까?", "알아들은 것: 고른 도구: 없음"] + [f"답: {line}" for line in FIXED_TEXTS[ADVICE].splitlines()]


def picked_reply(kind: str, *calls: tuple[str, str]) -> tuple[int, bytes]:
    return chat_reply(json.dumps({"kind": kind, "calls": [{"tool": tool, "text": text} for tool, text in calls]},
                                 ensure_ascii=False))


def test_the_command_answers_each_message(repo, capsys):
    server = FakeLlmServer().start()
    try:
        (repo / "configs" / "local.toml").write_text(server.settings_text(), encoding="utf-8")
        server.chat_replies += [picked_reply(ANSWERABLE, (EXPLAIN_WORD, "유상증자")), picked_reply(ADVICE)]
        exit_code = helper_pipeline.main(["유상증자가  뭐야?", "어떨까?", "오를까?"])
    finally:
        server.stop()

    shown = capsys.readouterr().out.splitlines()
    assert exit_code == ANSWERED
    assert all(line.startswith("[도우미] ") for line in shown)
    assert "[도우미] 말: 유상증자가 뭐야?" in shown and "[도우미] 말: 어떨까?" in shown and "[도우미] 말: 오를까?" in shown
    assert "[도우미]   범주: 증자·감자·사채 (financing)" in shown
    assert '[도우미] 알아들은 것: 조언을 묻는 말로 보았습니다: "오를까"이(가) 들어 있습니다. 모델에 묻지 않았습니다.' in shown
    assert [body["messages"][1]["content"] for body in server.chat_bodies] == ["사용자의 말: 유상증자가 뭐야?",
                                                                               "사용자의 말: 어떨까?"]
    assert not (repo / "data").exists()


def test_the_command_ends_with_zero_when_answered_and_two_when_not():
    assert (ANSWERED, NOT_ANSWERED) == (0, 2)


def test_the_command_looks_in_the_demo_data_when_asked(repo, capsys, monkeypatch):
    monkeypatch.delenv("DART_API_KEY", raising=False)
    with_demo_filings(load_settings(repo / "configs"))
    server = FakeLlmServer().start()
    try:
        (repo / "configs" / "local.toml").write_text(server.settings_text(), encoding="utf-8")
        server.chat_replies += [picked_reply(ANSWERABLE, (FIND_FILINGS, "가나전자"))] * 2
        helper_pipeline.main(["--demo", "--today", "2026-12-10", "가나전자 공시 보여줘"])
        in_demo = capsys.readouterr().out
        helper_pipeline.main(["--today", "2026-12-10", "가나전자 공시 보여줘"])
        in_real = capsys.readouterr().out
    finally:
        server.stop()

    assert "[도우미]   한 일: 자료: 견본 자료 / 조건: 회사 가나전자" in in_demo and "단일판매ㆍ공급계약체결" in in_demo
    assert "[도우미]   한 일: 저장된 공시가 없습니다." in in_real and "단일판매" not in in_real
    assert "새로 받지 못했습니다" not in in_demo + in_real     # --fresh 를 주지 않았으면 새로 받으려 하지도 않는다


def test_the_command_ends_with_two_when_the_model_cannot_be_asked(repo, capsys):
    assert helper_pipeline.main(["삼성전자 뉴스"]) == NOT_ANSWERED

    assert "[도우미] 답: 도구를 고르지 못했습니다: Ollama에 닿지 못했습니다" in capsys.readouterr().out


@pytest.mark.parametrize("file, said", [("prompts/helper_p2.toml", "프롬프트 파일이 없습니다"),
                                        ("helper_advice_words.toml", "조언을 묻는 말의 문구 파일이 없습니다")])
def test_the_command_says_why_it_cannot_run(repo, capsys, file, said):
    (repo / "configs" / file).unlink()

    assert helper_pipeline.main(["삼성전자 뉴스"]) == NOT_ANSWERED

    shown = capsys.readouterr().out
    assert shown.startswith(f"[도우미] 실행할 수 없음: {said}") and len(shown.splitlines()) == 1


def test_fresh_fetching_without_naver_keys_cannot_run(repo, capsys):
    assert helper_pipeline.main(["--fresh", "삼성전자 뉴스"]) == NOT_ANSWERED

    assert "[도우미] 실행할 수 없음: NAVER_CLIENT_ID이 없습니다" in capsys.readouterr().out


def test_fresh_and_demo_cannot_be_asked_together(repo):
    with pytest.raises(SystemExit) as stopped:
        helper_pipeline.main(["--fresh", "--demo", "삼성전자 뉴스"])

    assert stopped.value.code == 2


def test_an_empty_message_stops_the_command(repo, capsys):
    assert helper_pipeline.main(["   "]) == NOT_ANSWERED

    assert "[도우미] 실행할 수 없음: 하실 말을 적어 주세요" in capsys.readouterr().out


# ── 공시를 새로 받아 찾기 (가짜 DART) ─────────────────────────────────────────

LISTED = (
    ListedCompany("00000007", "시험회사7", "000007", "20260101"),
    ListedCompany("00000008", "시험회사8", "000008", "20260101"),
    ListedCompany("00126380", "삼성전자(주)", "005930", "20260101"),     # 정식 명칭이 종목 목록의 이름과 다르다
)
DIVIDEND, RIGHTS_ISSUE = "현금ㆍ현물배당결정", "주요사항보고서(유상증자결정)"


def dart(settings, filings_by_day: dict, *, limit: int = 50, max_pages: int = 2, page_count: int = 100):
    """가짜 DART를 보는, 공시를 새로 받아 찾을 곳."""
    fake = FakeDart({(day, "Y"): filings for day, filings in filings_by_day.items()})
    client = DartClient(API_KEY, throttle=Throttle(0), page_count=page_count, budget=RequestBudget(limit),
                        fetch=fake, sleep=lambda seconds: None)
    rules = load_rules(settings.rules_file, load_categories(settings.categories_file))
    return FreshFilings(client, LISTED, rules, max_pages), fake


def test_fresh_filings_of_a_company_are_fetched_and_not_stored(settings, repo):
    day = date(2026, 12, 8)
    fresh, fake = dart(settings, {day: [item(day, 7, report_nm=DIVIDEND), item(day, 8, report_nm=RIGHTS_ISSUE)]})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "시험회사7"), fresh_filings=fresh)

    tool = helper.answer("시험회사7 공시 보여줘", TODAY).tools[0]

    assert tool.did == (
        "DART 공시검색에 시험회사7(000007)의 2025-12-10~2026-12-10 공시를 새 것부터 물어 1건을 받았습니다 (요청 1번). "
        "받은 것은 저장하지 않았습니다.",
        "날짜를 말하지 않아 최근 1년을 물었습니다.",
        "조건: 회사 시험회사7 / 범주를 붙인 쪽: rule:v1 (받은 제목에 규칙을 그 자리에서 적용)",
        "조건에 모두 맞는 것 1건 (보여 주는 것 1건)")
    assert [(row.company, row.document.title, row.classification.category) for row in tool.rows] == [
        ("시험회사7", DIVIDEND, "shareholder_return")]
    assert tool.rows[0].document.source_url == "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261208000007"
    assert [(call["corp_code"], call["bgn_de"], call["end_de"]) for call in fake.calls] == [
        ("00000007", "20251210", "20261210")]
    assert not (repo / "data").exists()                    # 받은 것을 저장하지 않고, 자료 폴더도 만들지 않는다


def test_fresh_filings_without_a_company_ask_the_last_seven_days(settings):
    fresh, fake = dart(settings, {date(2026, 12, 9): [item(date(2026, 12, 9), 8, report_nm=RIGHTS_ISSUE)],
                                  date(2026, 12, 1): [item(date(2026, 12, 1), 7, report_nm=DIVIDEND)]})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("요즘 공시 보여줘", TODAY).tools[0]

    assert tool.did[0].startswith("DART 공시검색에 2026-12-04~2026-12-10 공시를 새 것부터 물어 1건을 받았습니다 (요청 1번).")
    assert tool.did[1] == "날짜를 말하지 않아 최근 7일을 물었습니다."
    assert tool.did[2] == "조건: 없음 (모든 공시) / 범주를 붙인 쪽: rule:v1 (받은 제목에 규칙을 그 자리에서 적용)"
    assert [row.company for row in tool.rows] == ["시험회사8"] and "corp_code" not in fake.calls[0]


def test_the_day_and_the_kind_of_event_said_in_the_message_are_applied_to_fresh_filings(settings):
    day = date(2026, 12, 9)
    fresh, fake = dart(settings, {day: [item(day, 7, report_nm=DIVIDEND), item(day, 8, report_nm=RIGHTS_ISSUE)]})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("어제 나온 배당 공시 있어?", TODAY).tools[0]

    assert (fake.calls[0]["bgn_de"], fake.calls[0]["end_de"]) == ("20261209", "20261209")
    assert tool.did[0].startswith("DART 공시검색에 2026-12-09~2026-12-09 공시를 새 것부터 물어 2건을 받았습니다")
    assert tool.did[1] == ("조건: 날짜 2026-12-09~2026-12-09, 범주 배당·자사주 / 범주를 붙인 쪽: rule:v1 "
                           "(받은 제목에 규칙을 그 자리에서 적용)")
    assert tool.did[2] == "조건에 모두 맞는 것 1건 (보여 주는 것 1건)"
    assert [row.document.title for row in tool.rows] == [DIVIDEND]


def test_fresh_filings_that_were_not_all_fetched_say_how_far_back_they_reached(settings):
    days = {date(2026, 12, 10): [item(date(2026, 12, 10), n) for n in (5, 6)],
            date(2026, 12, 9): [item(date(2026, 12, 9), n) for n in (3, 4)],
            date(2026, 12, 8): [item(date(2026, 12, 8), n) for n in (1, 2)]}
    fresh, fake = dart(settings, days, max_pages=2, page_count=2)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("요즘 공시 보여줘", TODAY).tools[0]

    assert "4건을 받았습니다 (요청 2번)" in tool.did[0]
    assert tool.did[2] == ("그 기간의 공시는 6건인데 새 것부터 4건만 받았습니다. "
                           "받은 것은 2026-12-09까지 닿았고, 그 앞의 것은 살피지 못했습니다.")


def test_only_so_many_fresh_filings_are_shown(settings):
    day = date(2026, 12, 9)
    fresh, _ = dart(settings, {day: [item(day, number, report_nm=DIVIDEND) for number in range(1, 13)]})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("어제 공시 보여줘", TODAY).tools[0]

    assert len(tool.rows) == settings.helper.rows_shown == 10
    assert "조건에 모두 맞는 것 12건 (보여 주는 것 10건)" in tool.did


def test_fresh_filings_without_a_stock_code_are_left_out_and_said(settings):
    day = date(2026, 12, 9)
    fresh, _ = dart(settings, {day: [item(day, 7, report_nm=DIVIDEND), item(day, 9) | {"stock_code": ""}]})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("어제 공시 보여줘", TODAY).tools[0]

    assert "종목 코드가 없는 회사의 공시(상장되지 않은 회사, 펀드 등) 1건은 뺐습니다." in tool.did
    assert [row.company for row in tool.rows] == ["시험회사7"]


def test_a_stock_of_the_stock_list_is_found_by_its_code_even_under_another_official_name(settings):
    day = date(2026, 12, 9)
    samsung = item(day, 1, report_nm=DIVIDEND) | {"corp_code": "00126380", "corp_name": "삼성전자", "stock_code": "005930"}
    fresh, fake = dart(settings, {day: [samsung]})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "삼성전자"), fresh_filings=fresh)

    tool = helper.answer("삼성전자 공시 보여줘", TODAY).tools[0]

    assert fake.calls[0]["corp_code"] == "00126380"
    assert tool.did[0].startswith("DART 공시검색에 삼성전자(주)(005930)의 ") and [row.company for row in tool.rows] == ["삼성전자"]


def test_the_company_named_in_the_message_is_used_when_the_model_handed_no_text(settings):
    fresh, fake = dart(settings, {})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("삼성전자 공시 보여줘", TODAY).tools[0]

    assert fake.calls[0]["corp_code"] == "00126380" and tool.rows == ()
    assert tool.did[-1] == "조건에 모두 맞는 것 0건 (보여 주는 것 0건)"


def test_a_company_that_is_not_listed_is_not_asked_and_the_stored_filings_are_searched(settings):
    with_demo_filings(settings)
    fresh, fake = dart(settings.for_demo(), {})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "시험회사"), fresh_filings=fresh, demo=True)

    tool = helper.answer("시험회사 공시 보여줘", TODAY).tools[0]

    assert tool.did[0] == ('DART의 회사 목록에 이름이 "시험회사"인 상장 회사가 없어 새로 받지 않았습니다. '
                           "이름에 그 말이 든 회사: 시험회사7, 시험회사8")
    assert tool.did[1:3] == ("저장된 공시에서 찾았습니다.", "자료: 견본 자료 / 조건: 회사 시험회사")
    assert fake.calls == []


def test_a_dart_error_is_said_and_the_stored_filings_are_searched(settings):
    with_demo_filings(settings)
    fresh, fake = dart(settings.for_demo(), {})
    fake.scripted = [{"status": "020", "message": "요청 제한을 초과하였습니다."}]
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "시험회사7"), fresh_filings=fresh, demo=True)

    tool = helper.answer("시험회사7 공시 보여줘", TODAY).tools[0]

    assert tool.did[0].startswith("새로 받지 못했습니다 (DartLimitExceeded: ") and API_KEY not in tool.did[0]
    assert tool.did[1] == "저장된 공시에서 찾았습니다."


def test_when_the_request_limit_is_spent_the_stored_filings_are_searched(settings):
    fresh, fake = dart(settings, {}, limit=1)
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "시험회사7"), fresh_filings=fresh)

    first = helper.answer("시험회사7 공시 보여줘", TODAY).tools[0]
    second = helper.answer("시험회사7 공시 보여줘", TODAY).tools[0]

    assert first.did[0].startswith("DART 공시검색에 시험회사7(000007)의 ")
    assert second.did[0].startswith("새로 받지 못했습니다 (RequestBudgetSpent: ")
    assert second.did[1] == "저장된 공시에서 찾았습니다." and len(fake.calls) == 1


def test_a_period_too_long_to_ask_without_a_company_is_said_and_not_asked(settings):
    fresh, fake = dart(settings, {})
    helper = helper_picking(settings, ToolCall(FIND_FILINGS), fresh_filings=fresh)

    tool = helper.answer("최근 100일 공시 보여줘", TODAY).tools[0]

    assert tool.did[0].startswith("새로 받지 못했습니다 (PeriodTooLong: 회사를 말하지 않으면 90일까지만 물을 수 있습니다")
    assert tool.did[1] == "저장된 공시에서 찾았습니다." and fake.calls == []


def test_the_reason_fresh_filings_cannot_be_fetched_is_said_before_the_stored_ones(settings):
    helper = helper_picking(settings, ToolCall(FIND_FILINGS, "가나전자"),
                            no_fresh_filings_reason="회사 고유번호 파일이 없습니다")

    tool = helper.answer("가나전자 공시 보여줘", TODAY).tools[0]

    assert tool.did[:2] == ("공시를 새로 받지 못했습니다: 회사 고유번호 파일이 없습니다", "저장된 공시에서 찾았습니다.")


def test_stored_filings_say_nothing_about_fetching_when_fresh_was_not_asked(settings):
    tool = helper_picking(settings, ToolCall(FIND_FILINGS, "가나전자")).answer("가나전자 공시 보여줘", TODAY).tools[0]

    assert tool.did[0] == "저장된 공시에서 찾았습니다." and not any("새로" in line for line in tool.did)


# ── 공시를 새로 받을 곳 열기 ──────────────────────────────────────────────────

def test_the_place_to_fetch_fresh_filings_opens_with_the_key_and_the_corp_code_file(settings, monkeypatch):
    monkeypatch.setenv("DART_API_KEY", API_KEY)
    settings.corp_codes_file.parent.mkdir(parents=True)
    settings.corp_codes_file.write_bytes(corp_code_file(("00000007", "시험회사7", "000007"), ("00000001", "비상장", "")))

    fresh = open_fresh_filings(settings)

    assert [company.name for company in fresh.companies] == ["시험회사7"]
    assert (fresh.max_pages, fresh.rules.labeler, fresh.source.requests_made) == (20, "rule:v1", 0)
    assert fresh_filings_or_reason(settings)[1] == ""


def test_the_place_to_fetch_fresh_filings_reads_its_limits_from_the_helper_settings(repo, monkeypatch):
    (repo / "configs" / "local.toml").write_text("[helper]\nmax_filing_requests = 7\nmax_filing_pages = 3\n",
                                                 encoding="utf-8")
    settings = load_settings(repo / "configs")
    monkeypatch.setenv("DART_API_KEY", API_KEY)
    settings.corp_codes_file.parent.mkdir(parents=True)
    settings.corp_codes_file.write_bytes(corp_code_file(("00000007", "시험회사7", "000007")))
    limits = []
    monkeypatch.setattr(helper_pipeline, "make_dart_client", lambda settings, budget: limits.append(budget.limit))

    fresh = open_fresh_filings(settings)

    assert (limits, fresh.max_pages) == ([7], 3)


def test_without_the_dart_key_the_reason_names_the_key_and_not_its_value(settings, monkeypatch):
    monkeypatch.delenv("DART_API_KEY", raising=False)

    fresh, reason = fresh_filings_or_reason(settings)

    assert fresh is None and "DART_API_KEY" in reason


def test_without_the_corp_code_file_the_reason_names_the_command_that_fetches_it(settings, monkeypatch):
    monkeypatch.setenv("DART_API_KEY", API_KEY)

    fresh, reason = fresh_filings_or_reason(settings)

    assert fresh is None and reason == "회사 고유번호 파일이 없습니다 (python -m kmec.pipelines.corp_codes 로 받습니다)"
    assert API_KEY not in reason


def test_a_corp_code_file_that_cannot_be_read_is_a_reason_not_a_crash(settings, monkeypatch):
    monkeypatch.setenv("DART_API_KEY", API_KEY)
    settings.corp_codes_file.parent.mkdir(parents=True)
    settings.corp_codes_file.write_bytes(b"broken")

    fresh, reason = fresh_filings_or_reason(settings)

    assert fresh is None and "읽을 수 없습니다" in reason


def test_the_fresh_command_says_why_filings_were_not_fetched_and_goes_on(repo, capsys, monkeypatch):
    for name in ("NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"):
        monkeypatch.setenv(name, "0123456789abcdef")              # 지어낸 값. 이 시험은 네이버에 묻지 않는다
    monkeypatch.delenv("DART_API_KEY", raising=False)
    server = FakeLlmServer().start()
    try:
        (repo / "configs" / "local.toml").write_text(server.settings_text(), encoding="utf-8")
        server.chat_replies += [picked_reply(ANSWERABLE, (FIND_FILINGS, "가나전자"))]
        exit_code = helper_pipeline.main(["--fresh", "--today", "2026-12-10", "가나전자 공시 보여줘"])
    finally:
        server.stop()

    shown = capsys.readouterr().out
    assert exit_code == ANSWERED
    assert "[도우미]   한 일: 공시를 새로 받지 못했습니다: " in shown and "DART_API_KEY" in shown
    assert "[도우미]   한 일: 저장된 공시에서 찾았습니다." in shown
