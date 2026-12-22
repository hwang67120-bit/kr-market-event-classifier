"""태그 붙이기: 세 가지 물음과 여섯 가지 방식. 제목은 지어낸 것이다."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
from tag_fixtures import TAG_SET, ScriptedClient, picked_many, picked_one

from kmec.domain.tags import TAG_METHODS, Tag, TagSet
from kmec.label.llm import InvalidPrompt
from kmec.label.tag_llm import (
    METHOD_NAMES,
    METHODS,
    NONE_CHOICE,
    Asking,
    NewsTagger,
    QuestionText,
    TagPrompt,
    TagResult,
    answers_shape,
    asks_model,
    load_tag_prompt,
    read_answers,
    tagger_name,
)
from kmec.label.theme_llm import NO, YES

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT = TagPrompt(
    1,
    pick_one=QuestionText("하나만 고른다", "태그:\n{choices}\n- {none}: 없음\n제목: {title}"),
    pick_many=QuestionText("모두 고른다", "태그:\n{choices}\n제목: {title}"),
    yes_no=QuestionText("{yes} 또는 {no}", "태그: {tag} ({description})\n제목: {title}"),
)
TITLE = "가나다, 지붕판 공장 준공"
ROOF, FIELD, BLADE = Tag("빛", "지붕판"), Tag("빛", "들판"), Tag("바람", "날개")


def tag(method: str, title: str, *answers: str) -> tuple[TagResult, ScriptedClient]:
    client = ScriptedClient(*answers)
    return NewsTagger(client, PROMPT, TAG_SET, method).tag(title), client


def users(client: ScriptedClient) -> list[str]:
    return [user for _, user, _ in client.asked]


# ── 세 가지 물음 ──────────────────────────────────────────────────────────────

def test_pick_one_lists_the_choices_and_allows_none():
    client = ScriptedClient(picked_one("바람"))
    asking = Asking(client, PROMPT, TITLE)
    assert asking.pick_one(TAG_SET.uppers) == "바람"
    system, user, shape = client.asked[0]
    assert system == "하나만 고른다"
    assert user == ("태그:\n- 빛: 빛으로 전기를 만드는 일\n- 바람: 바람으로 전기를 만드는 일\n"
                    f"- {NONE_CHOICE}: 없음\n제목: {TITLE}")
    assert shape["properties"]["answer"]["enum"] == ["빛", "바람", NONE_CHOICE]
    assert (asking.questions, asking.unread_answers) == (1, 0)


@pytest.mark.parametrize("answer, unread", [(picked_one(NONE_CHOICE), 0), (picked_one("물"), 1), ("글자", 1)])
def test_pick_one_gives_none_when_nothing_fits_or_the_answer_cannot_be_read(answer, unread):
    asking = Asking(ScriptedClient(answer), PROMPT, TITLE)
    assert asking.pick_one(TAG_SET.uppers) is None
    assert (asking.questions, asking.unread_answers) == (1, unread)


def test_pick_many_gives_every_picked_name_in_the_listed_order_once():
    client = ScriptedClient(picked_many("바람", "빛", "바람"))
    asking = Asking(client, PROMPT, TITLE)
    assert asking.pick_many(TAG_SET.uppers) == ("빛", "바람")
    assert client.asked[0][2] == answers_shape(["빛", "바람"])
    assert client.asked[0][0] == "모두 고른다" and NONE_CHOICE not in client.asked[0][1]


@pytest.mark.parametrize("answer, unread", [(picked_many(), 0), (picked_many("물"), 1), ("글자", 1),
                                            (json.dumps({"answers": "빛"}), 1), (json.dumps(["빛"]), 1)])
def test_pick_many_gives_nothing_when_none_fits_or_the_answer_cannot_be_read(answer, unread):
    asking = Asking(ScriptedClient(answer), PROMPT, TITLE)
    assert asking.pick_many(TAG_SET.uppers) == ()
    assert asking.unread_answers == unread


def test_read_answers_tells_an_empty_pick_from_an_unreadable_answer():
    assert read_answers(picked_many(), ["빛"]) == ()
    assert read_answers("{", ["빛"]) is None


def test_confirms_asks_about_one_tag_with_its_description():
    client = ScriptedClient(picked_one(YES), picked_one(NO), "글자")
    asking = Asking(client, PROMPT, TITLE)
    roof = TAG_SET.definition_of(ROOF)
    assert [asking.confirms(roof), asking.confirms(roof), asking.confirms(roof)] == [True, False, False]
    system, user, shape = client.asked[0]
    assert system == f"{YES} 또는 {NO}"
    assert user == f"태그: 지붕판 (지붕에 얹는 판)\n제목: {TITLE}"
    assert shape["properties"]["answer"]["enum"] == [YES, NO]
    assert (asking.questions, asking.unread_answers) == (3, 1)


# ── 방식 A: 모든 세부 태그 가운데 하나 ────────────────────────────────────────

def test_method_a_asks_once_among_every_detail():
    result, client = tag("A", TITLE, picked_one("날개"))
    assert result == TagResult(frozenset({BLADE}), questions=1, unread_answers=0)
    assert client.asked[0][2]["properties"]["answer"]["enum"] == ["지붕판", "들판", "날개", NONE_CHOICE]


def test_method_a_gives_no_tag_when_none_fits():
    assert tag("A", TITLE, picked_one(NONE_CHOICE))[0].tags == frozenset()


# ── 방식 B: 상위 하나, 세부 하나 ──────────────────────────────────────────────

def test_method_b_picks_an_upper_then_a_detail_under_it():
    result, client = tag("B", TITLE, picked_one("빛"), picked_one("들판"))
    assert result == TagResult(frozenset({FIELD}), questions=2, unread_answers=0)
    assert "- 지붕판: 지붕에 얹는 판\n- 들판: 들에 세우는 판" in users(client)[1]
    assert "날개" not in users(client)[1]                       # 고른 상위 태그의 세부 태그만 묻는다


def test_method_b_keeps_the_upper_alone_when_no_detail_fits():
    assert tag("B", TITLE, picked_one("빛"), picked_one(NONE_CHOICE))[0].tags == {Tag("빛")}


def test_method_b_stops_after_one_question_when_no_upper_fits():
    result, _ = tag("B", TITLE, picked_one(NONE_CHOICE))
    assert result == TagResult(frozenset(), questions=1, unread_answers=0)


# ── 방식 C: 상위 여럿, 세부 여럿 ──────────────────────────────────────────────

def test_method_c_gives_several_tags_for_a_title_about_several_things():
    result, client = tag("C", "가나다, 지붕판·들판 공장에 날개도 단다",
                         picked_many("빛", "바람"), picked_many("지붕판", "들판"), picked_many("날개"))
    assert result == TagResult(frozenset({ROOF, FIELD, BLADE}), questions=3, unread_answers=0)
    assert "지붕판" in users(client)[1] and "날개" in users(client)[2]      # 고른 상위 태그마다 세부를 묻는다


def test_method_c_keeps_the_upper_alone_when_no_detail_is_picked():
    assert tag("C", TITLE, picked_many("바람"), picked_many())[0].tags == {Tag("바람")}


def test_method_c_gives_no_tag_and_asks_once_when_no_upper_is_picked():
    result, _ = tag("C", "가나다, 신제품 과자 출시", picked_many())
    assert result == TagResult(frozenset(), questions=1, unread_answers=0)


def test_method_c_counts_unreadable_answers():
    result, _ = tag("C", TITLE, picked_many("빛"), "글자")
    assert result == TagResult(frozenset({Tag("빛")}), questions=2, unread_answers=1)


# ── 방식 D: 낱말로 후보, 하나씩 확인 ──────────────────────────────────────────

def test_method_d_confirms_each_tag_named_by_a_word():
    result, client = tag("D", "가나다, 지붕판과 날개 함께 만든다", picked_one(NO), picked_one(YES))
    assert result == TagResult(frozenset({ROOF}), questions=2, unread_answers=0)
    assert [user.splitlines()[0] for user in users(client)] == [
        "태그: 날개 (바람을 받는 날개)", "태그: 지붕판 (지붕에 얹는 판)"]       # 늘 같은 순서로 묻는다


def test_method_d_does_not_ask_when_no_word_is_in_the_title():
    result, client = tag("D", "가나다, 신제품 과자 출시")
    assert result == TagResult(frozenset(), questions=0, unread_answers=0)
    assert client.asked == []


def test_method_d_confirms_an_upper_only_candidate_with_the_upper_description():
    result, client = tag("D", "가나다, 빛 사업 진출", picked_one(YES))
    assert result.tags == {Tag("빛")}
    assert users(client)[0].startswith("태그: 빛 (빛으로 전기를 만드는 일)")


def test_method_e_gives_the_tags_named_by_words_without_asking():
    result, client = tag("E", "지붕판과 날개를 함께 만든다")
    assert result.tags == {ROOF, BLADE}                                  # 한 제목에 여러 개가 붙는다
    assert (result.questions, result.unread_answers) == (0, 0) and client.asked == []


def test_method_e_keeps_the_upper_alone_and_gives_nothing_without_a_word():
    assert tag("E", "가나다, 빛 사업 진출")[0].tags == {Tag("빛")}
    assert tag("E", "가나다, 신제품 과자 출시")[0].tags == frozenset()


# ── 방식 F: B와 D를 합침 ──────────────────────────────────────────────────────

def test_method_f_gives_what_either_b_or_d_gave():
    # B는 바람/날개 하나만 고르고, D는 낱말이 든 지붕판을 확인한다.
    result, client = tag("F", "가나다, 지붕판 공장 옆에 새 설비", picked_one("바람"), picked_one("날개"), picked_one(YES))
    assert result == TagResult(frozenset({BLADE, ROOF}), questions=3, unread_answers=0)
    assert [user.splitlines()[0] for user in users(client)][2] == "태그: 지붕판 (지붕에 얹는 판)"   # B를 먼저, D를 나중에


def test_method_f_keeps_what_b_found_when_no_word_is_in_the_title():
    result, _ = tag("F", "가나다, 신제품 과자 출시", picked_one("바람"), picked_one("날개"))
    assert result == TagResult(frozenset({BLADE}), questions=2, unread_answers=0)            # D는 묻지 않았다


def test_method_f_keeps_what_d_confirmed_when_b_found_nothing():
    result, _ = tag("F", "가나다, 지붕판 공장 준공", picked_one(NONE_CHOICE), picked_one(YES))
    assert result == TagResult(frozenset({ROOF}), questions=2, unread_answers=0)


def test_method_f_drops_the_upper_alone_when_the_other_side_gave_its_detail():
    result, _ = tag("F", "가나다, 지붕판 공장 준공", picked_one("빛"), picked_one(NONE_CHOICE), picked_one(YES))
    assert result.tags == {ROOF}                                         # B의 "빛"만 적은 태그는 뺀다
    nothing, _ = tag("F", "가나다, 지붕판 공장 준공", picked_one(NONE_CHOICE), picked_one(NO))
    assert nothing.tags == frozenset()


def test_method_f_counts_unreadable_answers_of_both():
    result, _ = tag("F", "가나다, 지붕판 공장 준공", "글자", "글자")
    assert result == TagResult(frozenset(), questions=2, unread_answers=2)


# ── 이름과 방식 목록 ──────────────────────────────────────────────────────────

def test_the_tagger_name_holds_everything_that_changes_the_tags():
    name = tagger_name("Fake-Model:1b", 2, "C", TAG_SET)
    assert name == f"llm:fake-model-1b:p2:tag-c:{TAG_SET.fingerprint}"            # 낱말을 보지 않는 방식
    tagger = NewsTagger(ScriptedClient(), PROMPT, TAG_SET, "D")
    assert tagger.name == f"llm:fake-model-1b:p1:tag-d:{TAG_SET.fingerprint}:{TAG_SET.words_fingerprint}"
    combined = tagger_name("Fake-Model:1b", 1, "F", TAG_SET)                       # 합친 방식도 낱말을 본다
    assert combined == f"llm:fake-model-1b:p1:tag-f:{TAG_SET.fingerprint}:{TAG_SET.words_fingerprint}"


def test_the_name_of_the_words_only_method_has_no_model_and_follows_the_words():
    name = tagger_name("Fake-Model:1b", 2, "E", TAG_SET)
    assert name == f"words:tag-e:{TAG_SET.fingerprint}:{TAG_SET.words_fingerprint}"
    assert tagger_name("Other-Model:9b", 7, "E", TAG_SET) == name                  # 모델과 프롬프트 판은 상관없다
    more_words = TagSet(TAG_SET.version, (replace(TAG_SET.uppers[0], words=("빛", "볕")), *TAG_SET.uppers[1:]))
    assert tagger_name("Fake-Model:1b", 2, "E", more_words) != name                # 낱말을 고치면 이름이 바뀐다
    assert tagger_name("Fake-Model:1b", 2, "C", more_words) == tagger_name("Fake-Model:1b", 2, "C", TAG_SET)


def test_only_the_words_only_method_does_not_ask_the_model():
    assert [method for method in TAG_METHODS if not asks_model(method)] == ["E"]
    assert not NewsTagger(ScriptedClient(), PROMPT, TAG_SET, "E").asks_model
    assert NewsTagger(ScriptedClient(), PROMPT, TAG_SET, "D").asks_model


def test_every_method_has_a_name_and_an_unknown_method_is_refused():
    assert tuple(METHODS) == tuple(METHOD_NAMES) == TAG_METHODS
    with pytest.raises(ValueError):
        NewsTagger(ScriptedClient(), PROMPT, TAG_SET, "Z")


# ── 프롬프트 파일 ─────────────────────────────────────────────────────────────

PROMPT_TEXT = '''
version = 3
[pick_one]
system = "하나"
user = "{choices} {none} {title}"
[pick_many]
system = "여럿"
user = "{choices} {title}"
[yes_no]
system = "{yes} {no}"
user = "{tag} {description} {title}"
'''


def load(tmp_path, text=PROMPT_TEXT, version=3):
    path = tmp_path / "tag_p3.toml"
    path.write_text(text, encoding="utf-8")
    return load_tag_prompt(path, version)


def test_a_prompt_file_is_read(tmp_path):
    prompt = load(tmp_path)
    assert (prompt.version, prompt.pick_many) == (3, QuestionText("여럿", "{choices} {title}"))
    assert len(prompt.fingerprint) == 12
    assert load(tmp_path, PROMPT_TEXT.replace("여럿", "모두")).fingerprint != prompt.fingerprint


@pytest.mark.parametrize("wrong", [
    PROMPT_TEXT.replace('user = "{choices} {title}"', 'user = "{choices}"'),            # 제목 자리 없음
    PROMPT_TEXT.replace('system = "하나"', 'system = "하나 {title}"'),                   # 지시문에 제목 자리
    PROMPT_TEXT.replace("{choices} {none} {title}", "{choices} {title}"),               # 없음 자리 없음
    PROMPT_TEXT.replace("{tag} {description} {title}", "{tag} {title}"),
    PROMPT_TEXT.replace('system = "여럿"', 'system = ""'),
    PROMPT_TEXT.split("[yes_no]")[0],
    PROMPT_TEXT + "\n[extra]\nsystem = \"x\"\n",
    "이것은 toml이 아니다 [",
])
def test_a_wrong_prompt_file_is_refused(tmp_path, wrong):
    with pytest.raises(InvalidPrompt):
        load(tmp_path, wrong)


def test_the_version_in_the_file_must_match_and_a_missing_file_is_refused(tmp_path):
    with pytest.raises(InvalidPrompt):
        load(tmp_path, version=4)
    with pytest.raises(InvalidPrompt):
        load_tag_prompt(tmp_path / "none.toml", 1)


def test_the_real_prompt_loads_and_keeps_its_system_text_the_same_for_every_title():
    prompt = load_tag_prompt(REPO_ROOT / "configs" / "prompts" / "tag_p1.toml", 1)
    for text in (prompt.pick_one, prompt.pick_many, prompt.yes_no):
        assert "{title}" not in text.system and "{choices}" not in text.system and "{tag}" not in text.system
