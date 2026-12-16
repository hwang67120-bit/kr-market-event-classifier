from datetime import date

import pytest

from kmec.domain.categories import PARSE_FAIL, Category, CategorySet
from kmec.domain.document import Document
from kmec.domain.label import Label
from kmec.label.llm import (
    MAX_EVIDENCE_CHARS,
    InvalidPrompt,
    LabelPrompt,
    LlmLabeler,
    answer_shape,
    describe_categories,
    labeler_name,
    load_prompt,
    read_answer,
)

# 아래 값은 모두 시험용으로 지어낸 것이다.
CATEGORIES = CategorySet(version=3, fallback="other", categories=(
    Category("financing", "증자", "유상증자와 사채"),
    Category("legal", "소송", "소송과 제재"),
    Category("other", "기타", "위에 들지 않는 것"),
))
PROMPT = LabelPrompt(1, "아래에서 고르세요.\n{categories}\n없으면 {fallback}.", "제목: {title}")
FILING = Document("dart:20260102000001", "dart", "000001", "가나다전자", "유상증자 결정", date(2026, 1, 2))


class FakeClient:
    model = "Fake/Model:7B"

    def __init__(self, answer: str):
        self._answer = answer
        self.asked: list[tuple[str, str, dict]] = []

    def model_digest(self) -> str:
        return "sha256:fake"

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        self.asked.append((system, user, answer_shape))
        return self._answer


# ── 프롬프트 ──────────────────────────────────────────────────────────────────

def test_categories_are_listed_one_per_line_in_their_order():
    assert describe_categories(CATEGORIES) == (
        "- financing: 증자 (유상증자와 사채)\n- legal: 소송 (소송과 제재)\n- other: 기타 (위에 들지 않는 것)"
    )


def test_system_text_gets_the_category_list_and_the_fallback_key():
    assert PROMPT.system_text(CATEGORIES) == (
        f"아래에서 고르세요.\n{describe_categories(CATEGORIES)}\n없으면 other."
    )


def test_user_text_gets_the_title_as_it_is():
    assert PROMPT.user_text("유상증자 {결정}") == "제목: 유상증자 {결정}"


def test_fingerprint_changes_when_the_wording_changes():
    reworded = LabelPrompt(1, PROMPT.system + " ", PROMPT.user)
    assert PROMPT.fingerprint == LabelPrompt(1, PROMPT.system, PROMPT.user).fingerprint
    assert PROMPT.fingerprint != reworded.fingerprint
    assert PROMPT.fingerprint != LabelPrompt(1, PROMPT.system, "글: {title}").fingerprint
    assert len(PROMPT.fingerprint) == 12


@pytest.mark.parametrize("version, system, user", [
    (0, "{categories}", "{title}"),                   # 판 번호가 1보다 작음
    (True, "{categories}", "{title}"),                # 숫자가 아님
    (1, "범주 목록 자리가 없음", "{title}"),
    (1, "{categories} {categories}", "{title}"),      # 범주 목록이 두 번
    (1, "{categories}", "제목 자리가 없음"),
    (1, "{categories}", "{title} {title}"),           # 제목이 두 번
    (1, "{categories} {title}", "{title}"),           # 제목이 지시문에도 들어감
    (1, "{categories}", "  "),                        # 빈 물음
    (1, "", "{title}"),                               # 빈 지시문
])
def test_malformed_prompts_are_rejected(version, system, user):
    with pytest.raises(InvalidPrompt):
        LabelPrompt(version, system, user)


def write_prompt(tmp_path, text: str):
    path = tmp_path / "label_p1.toml"
    path.write_text(text, encoding="utf-8")
    return path


GOOD_FILE = 'version = 1\nsystem = """\n고르세요.\n{categories}\n"""\nuser = """\n제목: {title}\n"""\n'


def test_prompt_file_is_read_without_the_blank_lines_around_it(tmp_path):
    prompt = load_prompt(write_prompt(tmp_path, GOOD_FILE), expected_version=1)
    assert (prompt.version, prompt.system, prompt.user) == (1, "고르세요.\n{categories}", "제목: {title}")


@pytest.mark.parametrize("text", [
    GOOD_FILE.replace("version = 1", "version = 2"),        # 파일 이름의 판과 안의 판이 다름
    GOOD_FILE + 'note = "x"\n',                             # 모르는 항목
    GOOD_FILE.replace("version = 1\n", ""),                 # 판이 없음
    'version = 1\nsystem = 3\nuser = "{title}"\n',          # 글자가 아님
    "version = 1\nsystem = \n",                             # TOML이 아님
    GOOD_FILE.replace("{categories}", ""),                  # 자리가 없음
])
def test_bad_prompt_files_are_rejected(tmp_path, text):
    with pytest.raises(InvalidPrompt):
        load_prompt(write_prompt(tmp_path, text), expected_version=1)


def test_missing_prompt_file_says_which_file(tmp_path):
    with pytest.raises(InvalidPrompt, match="label_p9.toml"):
        load_prompt(tmp_path / "label_p9.toml", expected_version=9)


# ── 답 읽기 ───────────────────────────────────────────────────────────────────

def test_answer_shape_allows_only_the_category_keys():
    assert answer_shape(CATEGORIES) == {
        "type": "object",
        "properties": {"category": {"type": "string", "enum": ["financing", "legal", "other"]}},
        "required": ["category"],
    }


@pytest.mark.parametrize("answer, expected", [
    ('{"category": "financing"}', "financing"),
    ('  {"category":"legal"}\n', "legal"),
    ('{"category": "other", "why": "x"}', "other"),
    ('{"category": "earnings"}', PARSE_FAIL),        # 목록에 없는 범주
    ('{"category": "Financing"}', PARSE_FAIL),       # 대소문자가 다름
    ('{"category": " financing"}', PARSE_FAIL),
    ('{"category": ["financing"]}', PARSE_FAIL),
    ('{"category": null}', PARSE_FAIL),
    ('{"label": "financing"}', PARSE_FAIL),          # 이름이 다름
    ('"financing"', PARSE_FAIL),                     # 묶음이 아님
    ("financing", PARSE_FAIL),                       # JSON이 아님
    ('{"category": "financ', PARSE_FAIL),            # 잘린 답
    ("", PARSE_FAIL),
])
def test_only_an_exact_category_key_is_accepted(answer, expected):
    assert read_answer(answer, CATEGORIES) == expected


# ── 라벨러 ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model, version, expected", [
    ("qwen2.5:latest", 1, "llm:qwen2.5-latest:p1"),
    ("qwen2.5:7b", 2, "llm:qwen2.5-7b:p2"),
    ("hf.co/Some-Org/Model_GGUF:Q4_K_M", 12, "llm:hf.co-some-org-model_gguf-q4_k_m:p12"),
])
def test_labeler_name_carries_the_model_and_the_prompt_version(model, version, expected):
    assert labeler_name(model, version) == expected
    Label("dart:20260102000001", expected, "other", 1)   # 라벨이 받아들이는 이름이어야 한다


def test_label_carries_the_category_the_answer_and_the_category_version():
    client = FakeClient('{"category": "financing"}')
    labeler = LlmLabeler(client, PROMPT, CATEGORIES)
    assert labeler.labeler == "llm:fake-model-7b:p1"
    assert labeler.label(FILING) == Label(FILING.doc_id, "llm:fake-model-7b:p1", "financing", 3,
                                          evidence='{"category": "financing"}')


def test_the_model_is_asked_with_the_filled_prompt_and_the_answer_shape():
    client = FakeClient('{"category": "legal"}')
    LlmLabeler(client, PROMPT, CATEGORIES).label(FILING)
    assert client.asked == [(PROMPT.system_text(CATEGORIES), "제목: 유상증자 결정", answer_shape(CATEGORIES))]


def test_an_unreadable_answer_is_kept_as_parse_fail_with_the_answer():
    label = LlmLabeler(FakeClient("잘 모르겠습니다"), PROMPT, CATEGORIES).label(FILING)
    assert (label.category, label.evidence) == (PARSE_FAIL, "잘 모르겠습니다")


def test_a_long_answer_is_cut_before_it_is_kept():
    label = LlmLabeler(FakeClient("가" * (MAX_EVIDENCE_CHARS + 50)), PROMPT, CATEGORIES).label(FILING)
    assert label.evidence == "가" * MAX_EVIDENCE_CHARS
