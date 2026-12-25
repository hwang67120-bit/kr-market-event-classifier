"""쉬운 설명 사전에서 찾기: 범주가 꼭 하나일 때만 설명을 주고, 없는 말과 여럿에 나오는 말에는 주지 않는지."""
from datetime import date

import pytest

from kmec.domain.categories import Category, CategorySet
from kmec.domain.explanation_lookup import (
    MAX_WORD_CHARS,
    MIN_WORD_CHARS,
    InvalidWord,
    checked_word,
    look_up_word,
)
from kmec.domain.explanations import NOT_NEEDED, Explanation, ExplanationSet

CONTRACT = Category("contract", "수주·공급계약", "수주, 공급계약 체결과 해지")
LEGAL = Category("legal", "소송·제재", "소송, 벌금 등 법적 분쟁")
OTHER = Category("other", "기타", "위에 들지 않는 사건, 시황")
CATEGORIES = CategorySet(1, "other", (CONTRACT, LEGAL, OTHER))


def explanation(category: str, easy: str, example: str) -> Explanation:
    return Explanation(category, easy, example, NOT_NEEDED, "시험용으로 지어낸 설명")


CONTRACT_EXPLAINED = explanation(
    "contract", "회사가 물건을 대 주기로 계약을 맺었다는 소식입니다. 기타 계약도 듭니다.", "가나다, 선박 부품 공급계약 체결")
LEGAL_EXPLAINED = explanation(
    "legal", "회사가 재판을 걸었거나 당했다는 소식입니다. 벌로 내는 돈은 과징금이라고 합니다.", "가나다, 하도급법 위반")
OTHER_EXPLAINED = explanation("other", "어디에도 들지 않는 글입니다. 정기 보고서도 여기에 듭니다.", "가나다, 분기보고서 제출")
# 사전에 적힌 차례를 범주 목록과 다르게 두었다. 찾은 범주는 범주 목록의 차례로 나와야 한다.
EXPLANATIONS = ExplanationSet(1, 1, date(2026, 12, 23), (OTHER_EXPLAINED, LEGAL_EXPLAINED, CONTRACT_EXPLAINED))


def look_up(written: str):
    return look_up_word(written, EXPLANATIONS, CATEGORIES)


# ── 찾을 말 받기 ──────────────────────────────────────────────────────────────

def test_a_written_word_becomes_one_line():
    assert checked_word("  정기 \n  보고서 ") == "정기 보고서"


@pytest.mark.parametrize("written", ["", "   ", "가", " 가 \n"])
def test_a_word_shorter_than_two_letters_is_refused(written):
    with pytest.raises(InvalidWord, match="너무 짧습니다"):
        checked_word(written)


def test_the_shortest_word_is_taken_and_spaces_around_it_do_not_count():
    assert MIN_WORD_CHARS == 2
    assert checked_word("가나") == "가나"
    with pytest.raises(InvalidWord):
        checked_word("가  ")                         # 뒤의 공백까지 세면 세 글자지만 글자는 하나다


def test_the_longest_word_is_taken_and_one_letter_more_is_refused():
    assert checked_word("가" * MAX_WORD_CHARS) == "가" * MAX_WORD_CHARS
    with pytest.raises(InvalidWord, match=f"{MAX_WORD_CHARS + 1}자"):
        checked_word("가" * (MAX_WORD_CHARS + 1))


def test_the_length_is_counted_after_the_word_became_one_line():
    written = "가" * 15 + "   \n " + "나" * 14      # 한 줄로 만들면 꼭 30자
    assert len(written) > MAX_WORD_CHARS and len(checked_word(written)) == MAX_WORD_CHARS


# ── 범주를 그대로 적음 ────────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["legal", "소송·제재", "  소송·제재  "])
def test_a_category_key_or_name_gives_that_category(written):
    found = look_up(written)
    assert found.names_a_category is True
    assert found.categories == (LEGAL,) and found.category == LEGAL
    assert found.explanation == LEGAL_EXPLAINED
    assert found.word == written.strip()


def test_a_category_name_wins_even_when_another_explanation_uses_the_same_word():
    """ "기타"는 수주·공급계약의 설명 글에도 나온다. 범주 이름을 그대로 적었으면 그 범주 하나다."""
    found = look_up("기타")
    assert found.names_a_category is True
    assert found.categories == (OTHER,) and found.explanation == OTHER_EXPLAINED


@pytest.mark.parametrize("written", ["lega", "LEGAL", "legal2", "contr", "other2"])
def test_something_like_a_category_key_is_not_a_category(written):
    found = look_up(written)
    assert (found.names_a_category, found.categories, found.explanation) == (False, (), None)


# ── 낱말을 적음 ───────────────────────────────────────────────────────────────

def test_a_word_in_one_explanation_gives_that_category_and_its_explanation():
    found = look_up("과징금")
    assert found.word == "과징금" and found.names_a_category is False
    assert found.categories == (LEGAL,) and found.category == LEGAL
    assert found.explanation == LEGAL_EXPLAINED


def test_a_word_in_the_last_category_gets_the_explanation_of_that_category():
    assert look_up("정기 보고서").explanation == OTHER_EXPLAINED


def test_a_part_of_a_category_name_is_looked_up_as_a_word():
    found = look_up("제재")                          # 이름 "소송·제재"에만 있고 설명 글에는 없다
    assert found.names_a_category is False
    assert found.categories == (LEGAL,) and found.explanation == LEGAL_EXPLAINED


@pytest.mark.parametrize("written, category", [("정기보고서", OTHER), ("과 징금", LEGAL), ("소송 · 제재", LEGAL)])
def test_spaces_are_ignored_on_both_sides(written, category):
    found = look_up(written)
    assert found.categories == (category,) and found.names_a_category is False


def test_the_word_is_kept_as_one_line():
    assert look_up("  정기 \n 보고서 ").word == "정기 보고서"


# ── 설명을 주지 않는 때 ───────────────────────────────────────────────────────

@pytest.mark.parametrize("written", ["양자컴퓨터", "과징금을", "무과징금"])
def test_a_word_that_is_nowhere_gives_no_category_and_no_explanation(written):
    found = look_up(written)
    assert found.word == written
    assert (found.names_a_category, found.categories, found.explanation, found.category) == (False, (), None, None)


def test_a_word_in_several_explanations_gives_their_categories_but_no_explanation():
    found = look_up("소식")                          # 수주·공급계약과 소송·제재의 설명에 나온다
    assert found.categories == (CONTRACT, LEGAL)     # 범주 목록의 차례
    assert found.explanation is None and found.category is None
    assert found.names_a_category is False


def test_a_word_in_every_explanation_lists_every_category():
    assert look_up("니다").categories == (CONTRACT, LEGAL, OTHER)


@pytest.mark.parametrize("written", ["선박", "가나다", "하도급법", "분기보고서"])
def test_a_word_that_is_only_in_a_made_up_example_is_not_found(written):
    assert look_up(written).categories == ()


@pytest.mark.parametrize("written", ["해지", "벌금", "시황"])
def test_a_word_that_is_only_in_the_text_for_the_prompt_is_not_found(written):
    assert look_up(written).categories == ()


def test_a_word_that_cannot_be_looked_up_is_refused():
    with pytest.raises(InvalidWord):
        look_up("가")
