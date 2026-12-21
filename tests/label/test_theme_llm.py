import pytest

from kmec.domain.themes import (
    CONFIRMED,
    REJECTED,
    UNREAD_VERDICT,
    UNRELATED_BUCKET,
    InvalidThemes,
    ThemeBucket,
    ThemeGroup,
)
from kmec.label.llm import InvalidPrompt
from kmec.label.theme_llm import (
    NO,
    UNREADABLE,
    YES,
    ChoiceQuestion,
    ThemePrompt,
    answer_shape,
    ask,
    bucket_question,
    confirmer_name,
    describe_buckets,
    load_theme_prompt,
    make_confirmer,
    read_choice,
    yes_no_question,
)

# 아래 칸과 프롬프트는 모두 시험용으로 지어낸 것이다.
GROUP = ThemeGroup((
    ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일"),
    ThemeBucket("바람", "바람으로 전기를 만드는 일"),
    ThemeBucket("물", "물로 전기를 만드는 일"),
))
BUCKET_PROMPT = ThemePrompt(1, "칸을 고른다.\n{buckets}\n- {unrelated}: 어느 칸도 아님", "제목: {title}")
YES_NO_PROMPT = ThemePrompt(
    1, '"{target}"({target_description})의 기사인가. {siblings}의 기사는 "{no}"다.', "제목: {title}")
CHOICES = ("햇빛", "바람", UNRELATED_BUCKET)


def said(choice: str) -> str:
    """모델이 그 답을 골랐을 때의 답 원문."""
    return f'{{"answer": "{choice}"}}'


class FakeClient:
    model = "fake-model:1b"

    def __init__(self, reply: str):
        self.reply = reply
        self.asked: list[tuple[str, str, dict]] = []

    def model_digest(self):
        return "sha256:fake-digest"

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        self.asked.append((system, user, answer_shape))
        return self.reply


# ── 프롬프트 ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("system, user", [
    ("지시문", "제목 자리가 없음"),
    ("지시문", "제목: {title} 그리고 또 {title}"),
    ("지시문 {title}", "제목: {title}"),      # 제목 자리는 물음에만 있어야 한다
])
def test_the_title_slot_belongs_in_the_user_text_once(system, user):
    with pytest.raises(InvalidPrompt, match="user에만 한 번"):
        ThemePrompt(1, system, user)


def test_a_changed_prompt_has_another_fingerprint():
    changed = ThemePrompt(1, BUCKET_PROMPT.system + " ", BUCKET_PROMPT.user)
    assert BUCKET_PROMPT.fingerprint == ThemePrompt(1, BUCKET_PROMPT.system, BUCKET_PROMPT.user).fingerprint
    assert changed.fingerprint != BUCKET_PROMPT.fingerprint


def test_a_prompt_file_is_read_with_its_version(tmp_path):
    path = tmp_path / "theme_bucket_p2.toml"
    path.write_text('version = 2\nsystem = """\n고른다 {buckets}\n"""\nuser = "제목: {title}"\n', encoding="utf-8")
    assert load_theme_prompt(path, 2) == ThemePrompt(2, "고른다 {buckets}", "제목: {title}")
    with pytest.raises(InvalidPrompt, match="다릅니다"):
        load_theme_prompt(path, 1)


# ── 물음 만들기 ───────────────────────────────────────────────────────────────

def test_buckets_are_described_one_per_line():
    assert describe_buckets(GROUP) == (
        "- 햇빛: 햇빛으로 전기를 만드는 일\n- 바람: 바람으로 전기를 만드는 일\n- 물: 물로 전기를 만드는 일")


def test_the_bucket_question_lists_every_bucket_and_keeps_only_the_target():
    question = bucket_question(BUCKET_PROMPT, GROUP, "바람")
    assert question == ChoiceQuestion(
        system=f"칸을 고른다.\n{describe_buckets(GROUP)}\n- 관계없음: 어느 칸도 아님",
        user="제목: {title}",
        choices=("햇빛", "바람", "물", "관계없음"),
        kept_choice="바람",
    )


def test_the_yes_no_question_names_the_target_and_its_siblings():
    question = yes_no_question(YES_NO_PROMPT, GROUP, "바람")
    assert question == ChoiceQuestion(
        system='"바람"(바람으로 전기를 만드는 일)의 기사인가. 햇빛, 물의 기사는 "아니오"다.',
        user="제목: {title}",
        choices=(YES, NO),
        kept_choice=YES,
    )


@pytest.mark.parametrize("make", [bucket_question, yes_no_question])
def test_a_target_outside_the_group_is_an_error(make):
    prompt = BUCKET_PROMPT if make is bucket_question else YES_NO_PROMPT
    with pytest.raises(InvalidThemes, match="묶음에 없는 칸"):
        make(prompt, GROUP, "불")


@pytest.mark.parametrize("system", [
    "칸을 고른다.\n{buckets}",                              # 채울 자리가 빠짐
    "칸을 고른다.\n{buckets}\n{unrelated}\n{fallback}",      # 채우지 않는 자리가 있음
])
def test_the_slots_of_the_prompt_must_be_exactly_the_ones_that_get_filled(system):
    with pytest.raises(InvalidPrompt, match="자리가 맞지 않습니다"):
        bucket_question(ThemePrompt(1, system, "제목: {title}"), GROUP, "바람")


def test_a_slot_like_text_inside_a_description_is_left_alone():
    """칸의 설명에 자리처럼 생긴 글자가 있어도 다시 채우지 않는다."""
    group = ThemeGroup((ThemeBucket("햇빛", "설명 {unrelated}"), ThemeBucket("바람", "설명")))
    assert "- 햇빛: 설명 {unrelated}\n" in bucket_question(BUCKET_PROMPT, group, "햇빛").system


# ── 답 읽기 ───────────────────────────────────────────────────────────────────

def test_the_answer_shape_allows_only_the_given_choices():
    assert answer_shape(CHOICES) == {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": ["햇빛", "바람", "관계없음"]}},
        "required": ["answer"],
    }


def test_a_listed_choice_is_read():
    assert read_choice(said("바람"), CHOICES) == "바람"


@pytest.mark.parametrize("answer", [
    said("불"),                     # 정해 둔 답이 아님
    "바람", "", "[]", '"바람"', '{"answer": 3}', '{"answer": ["바람"]}', '{"choice": "바람"}',
    '{"answer": "바람"',            # 끊긴 답
])
def test_anything_else_is_unreadable(answer):
    assert read_choice(answer, CHOICES) == UNREADABLE


# ── 묻기 ──────────────────────────────────────────────────────────────────────

def test_ask_sends_the_filled_question_and_returns_the_choice():
    question = bucket_question(BUCKET_PROMPT, GROUP, "바람")
    client = FakeClient(said("물"))
    assert ask(client, question, "가나다, 댐 공사 수주") == "물"
    assert client.asked == [(question.system, "제목: 가나다, 댐 공사 수주", answer_shape(question.choices))]


def test_ask_reports_an_unreadable_answer_instead_of_guessing():
    question = yes_no_question(YES_NO_PROMPT, GROUP, "바람")
    assert ask(FakeClient("글쎄요"), question, "제목") == UNREADABLE


# ── 테마 확인 ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply, verdict", [
    (said(YES), CONFIRMED),
    (said(NO), REJECTED),
    ("잘 모르겠습니다", UNREAD_VERDICT),
    (said("아마도"), UNREAD_VERDICT),           # 정해 둔 답이 아니면 읽지 못한 것이다. "예"로 치지 않는다
])
def test_the_confirmer_turns_the_yes_or_no_answer_into_a_verdict(reply, verdict):
    assert make_confirmer(FakeClient(reply), YES_NO_PROMPT, GROUP).verdict("가나다, 지붕 위 판 설치", "햇빛") == verdict


def test_the_confirmer_asks_about_the_theme_of_the_bucket_the_title_went_to():
    client = FakeClient(said(YES))
    confirmer = make_confirmer(client, YES_NO_PROMPT, GROUP)
    confirmer.verdict("라마바, 날개 공장 준공", "바람")
    confirmer.verdict("가나다, 지붕 위 판 설치", "햇빛")
    (wind_system, wind_user, shape), (sun_system, _, _) = client.asked
    assert wind_system == yes_no_question(YES_NO_PROMPT, GROUP, "바람").system
    assert sun_system == yes_no_question(YES_NO_PROMPT, GROUP, "햇빛").system
    assert wind_user == "제목: 라마바, 날개 공장 준공"
    assert shape == answer_shape((YES, NO))


def test_the_confirmer_has_a_question_for_every_theme_of_the_group_only():
    confirmer = make_confirmer(FakeClient(said(YES)), YES_NO_PROMPT, GROUP)
    assert tuple(confirmer.questions) == GROUP.names and confirmer.theme_group == GROUP.fingerprint
    with pytest.raises(KeyError):
        confirmer.verdict("가나다, 신제품 과자 출시", UNRELATED_BUCKET)   # "관계없음"으로 간 제목은 묻지 않는다


def test_the_confirmer_is_named_after_its_model_and_yes_no_prompt_version():
    confirmer = make_confirmer(FakeClient(said(YES)), YES_NO_PROMPT, GROUP)
    assert confirmer.name == "llm:fake-model-1b:p1" == confirmer_name("fake-model:1b", 1)
    assert confirmer_name("Other/Model:2b", 3) == "llm:other-model-2b:p3"
