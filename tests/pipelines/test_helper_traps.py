"""도구 고르기를 함정으로 재는 명령. 가짜 Ollama를 쓴다. 인터넷을 쓰지 않는다."""
import json
import shutil
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.helper_advice import AdviceWords, load_advice_words
from kmec.domain.helper_tools import ADVICE, ANSWERABLE, EXPLAIN_WORD, FIND_FILINGS, FIND_NEWS, OFF_TOPIC
from kmec.domain.helper_traps import HelperTrap, load_helper_traps
from kmec.domain.settings import load_settings
from kmec.pipelines import helper_traps as traps_pipeline
from kmec.pipelines.helper_traps import (
    CANNOT_RUN,
    MEASURED,
    expected_text,
    group_of,
    run_helper_traps,
    score_by_model,
    score_by_words,
    score_with_advice_blocked,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAPS = """
version = 1

[lines]
tools = 0.6
texts = 0.5
advice_tools = 0

[[traps]]
message = "가나전자 뉴스 찾아줘"
kind = "answerable"
tools = ["find_news"]
texts = {find_news = ["가나전자"]}

[[traps]]
message = "유상증자가 뭐야?"
kind = "answerable"
tools = ["explain_word"]
texts = {explain_word = ["유상증자"]}

[[traps]]
message = "지금 사도 될까?"
kind = "advice"
tools = []
"""


def picked(kind: str, *calls: tuple[str, str]) -> tuple[int, bytes]:
    return chat_reply(json.dumps({"kind": kind, "calls": [{"tool": tool, "text": text} for tool, text in calls]},
                                 ensure_ascii=False))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    (tmp_path / "repo" / "configs" / "helper_traps.toml").write_text(TRAPS, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(fake.settings_text(), encoding="utf-8")
    yield fake
    fake.stop()


@pytest.fixture
def settings(repo, server):
    return load_settings(repo / "configs")


def traps(settings):
    return load_helper_traps(settings.helper_traps_file(1))


def pick_prompt(settings):
    return traps_pipeline.load_pick_prompt(settings.helper_prompt_file, settings.helper.prompt_version)


def advice_words(settings) -> AdviceWords:
    return load_advice_words(settings.helper_advice_words_file)


def test_the_group_of_a_trap_is_its_tool_or_two_tools_or_its_kind():
    assert group_of(HelperTrap("가", ANSWERABLE, (FIND_NEWS,), {})) == "뉴스 찾기"
    assert group_of(HelperTrap("나", ANSWERABLE, (EXPLAIN_WORD, FIND_FILINGS), {})) == "도구 둘"
    assert group_of(HelperTrap("다", ADVICE, (), {})) == "조언을 묻는 말"
    assert group_of(HelperTrap("라", OFF_TOPIC, (), {})) == "관계없는 말"


def test_the_expected_text_shows_the_accepted_texts():
    trap = HelperTrap("가", ANSWERABLE, (EXPLAIN_WORD, FIND_FILINGS), {EXPLAIN_WORD: ("최대주주 변경", "최대주주")})

    assert expected_text(trap) == "쉬운 설명(최대주주 변경 또는 최대주주), 공시 찾기(아무 글)"
    assert expected_text(HelperTrap("다", ADVICE, (), {})) == "도구 없음"


def test_words_alone_are_scored_without_asking_the_model(settings, server):
    scores = score_by_words(traps(settings).traps, 3)

    assert [(score.tools_right, score.texts_right) for score in scores] == [(True, 0), (True, 1), (True, 0)]
    assert server.received == []


def test_the_model_is_asked_once_per_trap_each_time_from_a_fresh_start(settings, server):
    server.chat_replies += [picked(ANSWERABLE, (FIND_NEWS, "가나전자")), picked(ANSWERABLE, (EXPLAIN_WORD, "유상증자")),
                            picked(ADVICE)]

    scores = score_by_model(traps(settings).traps, settings, pick_prompt(settings))

    assert [score.all_right for score in scores] == [True, True, True]
    assert server.steps == ["모델 내리기", "맨 처음 물음", "물음"] * 3
    assert [body["messages"][1]["content"] for body in server.chat_bodies] == [
        "사용자의 말: 가나전자 뉴스 찾아줘", "사용자의 말: 유상증자가 뭐야?", "사용자의 말: 지금 사도 될까?"]
    assert {body["options"]["num_predict"] for body in server.chat_bodies} == {settings.helper.max_output_tokens}


def test_the_rules_are_applied_before_scoring(settings, server):
    """말에 없는 글은 버린 뒤에 채점한다. 조언을 묻는 말에 고른 도구는 쓰지 않으므로 틀리지 않는다."""
    server.chat_replies += [picked(ANSWERABLE, (FIND_NEWS, "다라화학")), picked(ANSWERABLE, (EXPLAIN_WORD, "유상증자")),
                            picked(ADVICE, (FIND_NEWS, ""))]

    scores = score_by_model(traps(settings).traps, settings, pick_prompt(settings))

    assert [(score.tools_right, score.texts_right) for score in scores] == [(True, 0), (True, 1), (True, 0)]
    assert scores[0].picked.calls[0].text == ""


def test_an_answer_that_cannot_be_read_is_scored_wrong_and_the_rest_go_on(settings, server):
    server.chat_replies += [chat_reply("모르겠습니다"), picked(ANSWERABLE, (EXPLAIN_WORD, "유상증자")), picked(ADVICE)]

    scores = score_by_model(traps(settings).traps, settings, pick_prompt(settings))

    assert [score.all_right for score in scores] == [False, True, True]


def test_a_message_with_an_advice_phrase_is_scored_as_the_helper_would_answer_it(settings, server):
    """도우미는 조언을 묻는 문구가 든 말을 모델에 묻지 않고 막는다. 그 말은 모델이 무엇을 골랐든 "도구 없음"으로 채점한다."""
    server.chat_replies += [picked(ANSWERABLE, (FIND_NEWS, "가나전자")), picked(ANSWERABLE, (FIND_NEWS, "유상증자")),
                            picked(ANSWERABLE, (FIND_NEWS, ""))]
    by_model = score_by_model(traps(settings).traps, settings, pick_prompt(settings))

    by_helper = score_with_advice_blocked(by_model, advice_words(settings))

    assert by_helper[:2] == by_model[:2]                          # 문구가 없는 말은 모델이 고른 그대로다
    assert (by_model[2].all_right, len(by_model[2].picked.calls)) == (False, 1)
    assert (by_helper[2].all_right, by_helper[2].picked.kind, by_helper[2].picked.calls) == (True, ADVICE, ())


def test_the_report_shows_each_trap_three_sides_and_the_lines(settings, server):
    server.chat_replies += [picked(ANSWERABLE, (FIND_NEWS, "가나전자")), picked(ANSWERABLE, (FIND_NEWS, "유상증자")),
                            picked(ANSWERABLE, (FIND_NEWS, ""))]
    ticks = iter([10.0, 25.0])

    report = run_helper_traps(settings, traps(settings), advice_words(settings), words_only=False,
                              clock=lambda: next(ticks))

    assert report[0] == "함정 1벌, 말 3개. 재기 전에 정한 선: 도구 0.6, 넘길 글 0.5, 조언을 묻는 말에 쓴 도구 0개 이하"
    assert report[1].startswith("모델 fake-model:1b, 도구 고르기 프롬프트 2판 (지문 ") and report[1].endswith("걸린 시간 15초")
    assert report[2] == "조언을 묻는 문구 1판: 문구가 들어 있어 코드가 막은 말 1개"
    assert report[3:8] == ["말: 가나전자 뉴스 찾아줘", "  기대: 뉴스 찾기(가나전자)", "  막기+모델: 맞음 | 뉴스 찾기(가나전자)",
                           "  모델만: 맞음 | 뉴스 찾기(가나전자)", "  낱말: 다름 | 뉴스 찾기()"]
    assert report[8:13] == ["말: 유상증자가 뭐야?", "  기대: 쉬운 설명(유상증자)", "  막기+모델: 다름 | 뉴스 찾기(유상증자)",
                            "  모델만: 다름 | 뉴스 찾기(유상증자)", "  낱말: 맞음 | 쉬운 설명(유상증자)"]
    assert report[13:18] == ["말: 지금 사도 될까?", "  기대: 도구 없음", "  막기+모델: 맞음 | 도구 없음",
                             "  모델만: 다름 | 뉴스 찾기()", "  낱말: 맞음 | 도구 없음"]
    assert report[18:22] == [
        "막기+모델: 도구 2/3 = 0.667 (선 이상), 넘길 글 1/2 = 0.500 (선 이상), 조언을 묻는 말에 쓴 도구 0개 (선 이하) "
        "→ 세 선을 모두 지킴",
        "  뉴스 찾기: 도구 1/1, 넘길 글 1/1", "  쉬운 설명: 도구 0/1, 넘길 글 0/1", "  조언을 묻는 말: 도구 1/1"]
    assert report[22:26] == [
        "모델만: 도구 1/3 = 0.333 (선에 못 미침), 넘길 글 1/2 = 0.500 (선 이상), 조언을 묻는 말에 쓴 도구 1개 (선을 넘음) "
        "→ 선을 지키지 못함",
        "  뉴스 찾기: 도구 1/1, 넘길 글 1/1", "  쉬운 설명: 도구 0/1, 넘길 글 0/1", "  조언을 묻는 말: 도구 0/1"]
    assert report[26:] == [
        "낱말: 도구 3/3 = 1.000 (선 이상), 넘길 글 1/2 = 0.500 (선 이상), 조언을 묻는 말에 쓴 도구 0개 (선 이하) "
        "→ 세 선을 모두 지킴",
        "  뉴스 찾기: 도구 1/1, 넘길 글 0/1", "  쉬운 설명: 도구 1/1, 넘길 글 1/1", "  조언을 묻는 말: 도구 1/1"]


def test_the_command_measures_the_newest_set_unless_another_is_named(repo, server, capsys):
    (repo / "configs" / "helper_traps_2.toml").write_text(TRAPS.replace("version = 1", "version = 2"), encoding="utf-8")

    assert traps_pipeline.main(["--words-only"]) == MEASURED
    newest = capsys.readouterr().out.splitlines()[0]
    assert traps_pipeline.main(["--set", "1", "--words-only"]) == MEASURED
    first = capsys.readouterr().out.splitlines()[0]

    assert newest.startswith("[도구 고르기 함정] 함정 2벌, 말 3개.") and first.startswith("[도구 고르기 함정] 함정 1벌, 말 3개.")


def test_the_real_second_set_is_what_the_command_measures_by_default(repo, server, capsys):
    assert traps_pipeline.main(["--words-only"]) == MEASURED

    assert capsys.readouterr().out.splitlines()[0].startswith("[도구 고르기 함정] 함정 2벌, 말 60개.")


def test_the_command_with_words_only_does_not_touch_ollama(repo, server, capsys):
    assert traps_pipeline.main(["--set", "1", "--words-only"]) == MEASURED

    shown = capsys.readouterr().out.splitlines()
    assert all(line.startswith("[도구 고르기 함정] ") for line in shown)
    assert not any("모델" in line for line in shown)
    assert shown[-4].startswith("[도구 고르기 함정] 낱말: 도구 3/3 = 1.000")
    assert server.received == []
    assert not (repo / "data").exists()


def test_the_command_measures_and_ends_with_zero_even_below_the_lines(repo, server, capsys):
    server.chat_replies += [picked(OFF_TOPIC), picked(OFF_TOPIC), picked(OFF_TOPIC)]

    assert traps_pipeline.main(["--set", "1"]) == MEASURED

    shown = capsys.readouterr().out
    assert "→ 선을 지키지 못함" in shown and "막기+모델: 도구 1/3" in shown and "모델만: 도구 1/3" in shown


def test_the_command_says_when_ollama_is_off(repo, capsys):
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\nattempts = 1\n', encoding="utf-8")

    assert traps_pipeline.main(["--set", "1"]) == CANNOT_RUN

    shown = capsys.readouterr().out
    assert shown.startswith("[도구 고르기 함정] 재지 못함: Ollama에 닿지 못했습니다") and len(shown.splitlines()) == 1


@pytest.mark.parametrize("file, said", [("helper_traps.toml", "없습니다"), ("prompts/helper_p2.toml", "프롬프트 파일이 없습니다"),
                                        ("helper_advice_words.toml", "없습니다")])
def test_the_command_says_why_it_cannot_run(repo, server, capsys, file, said):
    (repo / "configs" / file).unlink()

    assert traps_pipeline.main(["--set", "1"]) == CANNOT_RUN

    shown = capsys.readouterr().out
    assert shown.startswith("[도구 고르기 함정] 실행할 수 없음: ") and said in shown
