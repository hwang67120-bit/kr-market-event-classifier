"""LLM 라벨의 분류 근거: 모델이 적은 것을 그대로 믿지 않고 거르는지.

함정은 셋이다. 제목에 없는 근거, 좋고 나쁨을 단정하는 이유, 읽을 수 없는 답.
"""
import json

import pytest

from kmec.domain.categories import PARSE_FAIL, Category, CategorySet, UnknownCategory
from kmec.domain.evidence import MAX_REASON_CHARS, Evidence
from kmec.domain.label import Label
from kmec.label.llm_evidence import JUDGMENT_WORDS, MAX_QUOTED_CHARS, llm_evidence

# 시험용으로 지어낸 범주 목록, 제목, 답이다.
CATEGORIES = CategorySet(version=3, fallback="other", categories=(
    Category("financing", "증자·감자·사채", "증자"),
    Category("legal", "소송·제재", "소송"),
    Category("other", "기타", "나머지"),
))
TITLE = "가나다전자, 5천억 원 규모 유상 증자 결정"
REASON = "주식을 새로 찍어 팔기로 했다는 제목입니다."
CHOSE = "모델이 '증자·감자·사채' 범주를 골랐습니다."
NO_PHRASE = ("모델이 근거로 든 말이 없습니다.",)


def answer(**fields) -> str:
    return json.dumps({"category": "financing", **fields}, ensure_ascii=False)


def llm_label(stored: str | None, category: str = "financing", labeler: str = "llm:qwen3-8b:p2") -> Label:
    return Label("news:000001:0123456789abcdef", labeler, category, 3, evidence=stored)


def evidence_of(stored: str | None, title: str = TITLE, **label_values) -> Evidence:
    return llm_evidence(title, llm_label(stored, **label_values), CATEGORIES)


# ── 멀쩡한 답 ─────────────────────────────────────────────────────────────────

def test_a_phrase_from_the_title_and_a_plain_reason_are_kept():
    assert evidence_of(answer(evidence="유상 증자", reason=REASON)) == Evidence(REASON, phrases=("유상 증자",))


def test_the_phrase_is_written_as_the_title_writes_it():
    found = evidence_of(answer(evidence="유상증자 결정", reason=REASON))      # 모델은 붙여 썼고 제목은 띄어 썼다
    assert found.phrases == ("유상 증자 결정",)
    assert found.phrases[0] in TITLE
    assert found.notes == ()


def test_an_llm_label_has_no_terms():
    # 근거 낱말은 규칙 파일에 적힌 낱말이다. 모델에게는 그런 것이 없다.
    assert evidence_of(answer(evidence="유상 증자", reason=REASON)).terms == ()


# ── 함정 1: 제목에 없는 근거 ──────────────────────────────────────────────────

@pytest.mark.parametrize("claimed", [
    "전환사채 발행",                 # 제목에 없는 말
    "유상증자를 결정했다",            # 제목의 말을 풀어 쓴 것
    "가나다 전자가 유상 증자",        # 제목에 없는 글자("가")가 끼었다
    "5천억원 규모의 유상증자",
    "GANADA",
])
def test_a_phrase_that_is_not_in_the_title_is_left_out_and_said_so(claimed):
    found = evidence_of(answer(evidence=claimed, reason=REASON))
    assert found.phrases == ()
    assert found.notes == (f'모델이 근거로 든 말 "{claimed}": 제목에 없어서 뺐습니다.',)
    assert found.reason == REASON               # 이유는 그대로 보인다


@pytest.mark.parametrize("claimed", ["", "   ", "\n", None, 3, ["유상 증자"], {"text": "유상 증자"}, True])
def test_no_phrase_is_said_plainly(claimed):
    found = evidence_of(answer(evidence=claimed, reason=REASON))
    assert (found.phrases, found.notes) == ((), NO_PHRASE)


def test_a_missing_evidence_field_is_the_same_as_no_phrase():
    found = evidence_of(answer(reason=REASON))
    assert (found.reason, found.phrases, found.notes) == (REASON, (), NO_PHRASE)


def test_a_long_made_up_phrase_is_cut_and_put_on_one_line_when_it_is_quoted():
    claimed = "없는 말\n" + "가" * 200
    (note,) = evidence_of(answer(evidence=claimed, reason=REASON)).notes
    quoted = note.split('"')[1]
    assert len(quoted) == MAX_QUOTED_CHARS and quoted.endswith("…") and quoted.startswith("없는 말 가")
    assert "\n" not in note


# ── 함정 2: 이유 ──────────────────────────────────────────────────────────────

# 거를 낱말을 여기에 따로 적는다. 코드의 목록을 그대로 쓰면, 목록에서 낱말이 빠져도 시험이 같이 줄어 통과한다.
WORDS_TO_HIDE = ("호재", "악재", "긍정적", "부정적", "추천", "유망", "수익률", "사야", "팔아야")


def test_the_words_to_hide_are_the_ones_written_here():
    assert sorted(JUDGMENT_WORDS) == sorted(WORDS_TO_HIDE)


@pytest.mark.parametrize("word", WORDS_TO_HIDE)
def test_a_reason_that_judges_good_or_bad_is_not_shown(word):
    found = evidence_of(answer(evidence="유상 증자", reason=f"회사에 {word} 소식이라고 볼 수 있습니다."))
    assert found.reason == f"{CHOSE} 모델이 적은 이유에는 좋고 나쁨을 단정하는 말이 있어 보이지 않습니다."
    assert word not in found.reason
    assert found.phrases == ("유상 증자",)       # 근거 문구는 그대로 둔다


@pytest.mark.parametrize("reason", [
    "공개매수를 한다는 제목입니다.",              # "매수"가 들어 있지만 제목의 사실이다
    "영업이익이 하락했다는 실적 소식입니다.",
    "주요주주가 주식을 매도했다고 신고한 것입니다.",
])
def test_a_reason_that_only_repeats_a_fact_of_the_title_is_shown(reason):
    assert evidence_of(answer(evidence="유상 증자", reason=reason)).reason == reason


@pytest.mark.parametrize("reason", ["", "   ", "\n\t", None, 7, ["이유"], {"text": "이유"}])
def test_no_reason_is_said_plainly(reason):
    found = evidence_of(answer(evidence="유상 증자", reason=reason))
    assert found.reason == f"{CHOSE} 이유는 적지 않았습니다."


def test_a_missing_reason_field_is_the_same_as_no_reason():
    found = evidence_of(answer(evidence="유상 증자"))
    assert (found.reason, found.phrases) == (f"{CHOSE} 이유는 적지 않았습니다.", ("유상 증자",))


def test_a_reason_is_put_on_one_line():
    found = evidence_of(answer(evidence="유상 증자", reason="  주식을 새로\n찍어   판다는\t제목입니다. "))
    assert found.reason == "주식을 새로 찍어 판다는 제목입니다."


def test_a_long_reason_is_cut():
    found = evidence_of(answer(evidence="유상 증자", reason="가" * (MAX_REASON_CHARS + 30)))
    assert found.reason == "가" * (MAX_REASON_CHARS - 1) + "…"
    assert evidence_of(answer(evidence="유상 증자", reason="가" * MAX_REASON_CHARS)).reason == "가" * MAX_REASON_CHARS


# ── 함정 3: 읽을 수 없는 답 ───────────────────────────────────────────────────

def test_a_label_from_a_prompt_that_asked_for_the_category_only_says_so():
    found = evidence_of('{"category": "financing"}', labeler="llm:qwen3-8b:p1")
    assert found == Evidence(f"{CHOSE} 근거와 이유는 받지 않았습니다.")


@pytest.mark.parametrize("stored", [
    answer(evidence="유상 증자", reason=REASON)[:40],       # 저장할 때 잘린 답
    "유상증자 같습니다",
    '["financing"]',
    '"financing"',
    "",
    None,
])
def test_a_stored_answer_that_cannot_be_read_gives_no_made_up_reason(stored):
    assert evidence_of(stored) == Evidence(f"{CHOSE} 저장된 답이 온전하지 않아 근거와 이유를 읽을 수 없습니다.")


def test_a_parse_fail_label_says_that_no_category_was_chosen():
    found = evidence_of("잘 모르겠습니다", category=PARSE_FAIL)
    assert found == Evidence("모델의 답을 읽지 못해 범주를 정하지 못했습니다.")


def test_the_category_comes_from_the_label_not_from_the_stored_answer():
    stored = json.dumps({"category": "legal", "evidence": "유상 증자", "reason": ""}, ensure_ascii=False)
    assert evidence_of(stored, category="financing").reason == f"{CHOSE} 이유는 적지 않았습니다."


# ── 잘못 부른 경우 ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("labeler", ["rule:v1", "human:me", "llms:qwen3-8b:p2", "xllm:qwen3-8b:p2"])
def test_a_label_that_the_model_did_not_make_is_refused(labeler):
    with pytest.raises(ValueError, match="LLM이 붙인 라벨이 아닙니다"):
        evidence_of(answer(evidence="유상 증자", reason=REASON), labeler=labeler)


def test_a_category_that_is_not_in_the_list_is_an_error():
    with pytest.raises(UnknownCategory):
        evidence_of(answer(evidence="유상 증자", reason=REASON), category="mna")


# ── 무엇이 오든 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stored", [
    answer(evidence="유상 증자", reason=REASON),
    answer(evidence="없는 말", reason="호재입니다."),
    answer(evidence="\n", reason="\n"),
    answer(evidence="가나다전자, 5천억 원 규모 유상 증자 결정", reason=REASON),     # 제목 전체를 근거로 든 답
    answer(evidence=None, reason=None),
    answer(),
    "{}",
    "깨진 답",
])
def test_every_phrase_is_in_the_title_and_the_reason_is_never_empty(stored):
    found = evidence_of(stored)
    assert all(phrase in TITLE for phrase in found.phrases)
    assert found.reason.strip()
    assert all(word not in found.reason for word in JUDGMENT_WORDS)
