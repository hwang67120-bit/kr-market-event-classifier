"""쉬운 설명 사전: 범주마다 설명과 예시가 하나씩 있고, 확인하지 못한 것을 확인한 것처럼 적을 수 없는지."""
from datetime import date

import pytest

from kmec.domain.categories import Category, CategorySet
from kmec.domain.explanations import (
    ADVICE_WORDS,
    FULL,
    MAX_EASY_CHARS,
    MAX_EXAMPLE_CHARS,
    NOT_CHECKED,
    NOT_NEEDED,
    PARTIAL,
    SOURCE_CHECK_NAMES,
    SOURCE_CHECKS,
    Explanation,
    InvalidExplanations,
    Source,
    load_explanations,
)

CATEGORIES = CategorySet(3, "other", (Category("contract", "수주", "수주와 공급계약"), Category("other", "기타", "나머지")))
GUIDE = Source("공시 안내", "https://example.org/guide")
EXAMPLE = "가나다, 공급계약 체결"


def explained(easy="설명입니다.", check=NOT_NEEDED, note="까닭", sources=(), example=EXAMPLE):
    """시험에서 볼 값만 바꾼 설명 하나."""
    return Explanation("contract", easy, example, check, note, sources)

GOOD_TOML = """
version = 1
category_version = 3
sources_read_on = 2026-12-23

[[explanation]]
category = "contract"
easy = "회사가 물건을 대 주기로 계약을 맺었다는 소식입니다."
example = "가나다, 공급계약 체결"
source_check = "full"

[[explanation.sources]]
name = "공시 안내"
url = "https://example.org/guide"

[[explanation]]
category = "other"
easy = "어디에도 들지 않는 소식입니다."
example = "가나다, 분기보고서 제출"
source_check = "not_needed"
source_note = "이 프로젝트가 정한 범주다."
"""


def load(tmp_path, text):
    path = tmp_path / "explanations.toml"
    path.write_text(text, encoding="utf-8")
    return load_explanations(path, CATEGORIES)


def changed(old, new):
    assert GOOD_TOML.count(old) == 1
    return GOOD_TOML.replace(old, new)


# ── 읽기 ──────────────────────────────────────────────────────────────────────

def test_a_good_file_gives_one_explanation_per_category(tmp_path):
    explanations = load(tmp_path, GOOD_TOML)
    assert (explanations.version, explanations.category_version) == (1, 3)
    assert explanations.sources_read_on == date(2026, 12, 23)
    assert explanations.of("contract") == Explanation(
        "contract", "회사가 물건을 대 주기로 계약을 맺었다는 소식입니다.", EXAMPLE, FULL, "", (GUIDE,))
    assert explanations.of("other").source_check == NOT_NEEDED


def test_asking_for_a_category_that_is_not_explained_fails(tmp_path):
    with pytest.raises(InvalidExplanations, match="사전에 없는 범주"):
        load(tmp_path, GOOD_TOML).of("earnings")


# ── 범주 목록과 맞는지 ────────────────────────────────────────────────────────

def test_a_category_without_explanation_is_rejected(tmp_path):
    only_contract = GOOD_TOML.split("[[explanation]]\ncategory = \"other\"")[0]
    with pytest.raises(InvalidExplanations, match=r"빠짐: \['other'\]"):
        load(tmp_path, only_contract)


def one_more(category):
    """범주마다 설명이 다 있는 파일에 설명 하나를 더 붙인다. 빠진 범주는 없으므로 다른 까닭으로는 걸리지 않는다."""
    return GOOD_TOML + f'''
[[explanation]]
category = "{category}"
easy = "덧붙인 설명입니다."
example = "가나다, 덧붙인 예시"
source_check = "not_needed"
source_note = "까닭"
'''


def test_an_explanation_of_an_unknown_category_is_rejected(tmp_path):
    with pytest.raises(InvalidExplanations, match=r"두 번 나옴: \[\], 빠짐: \[\], 범주 목록에 없음: \['earnings'\]"):
        load(tmp_path, one_more("earnings"))


def test_two_explanations_of_one_category_are_rejected(tmp_path):
    with pytest.raises(InvalidExplanations, match=r"두 번 나옴: \['contract'\], 빠짐: \[\], 범주 목록에 없음: \[\]"):
        load(tmp_path, one_more("contract"))


def test_explanations_written_for_another_category_version_are_rejected(tmp_path):
    with pytest.raises(InvalidExplanations, match="범주 2판에 맞춰 쓴 것인데 지금 범주는 3판"):
        load(tmp_path, changed("category_version = 3", "category_version = 2"))


# ── 설명의 글 ─────────────────────────────────────────────────────────────────

def test_the_easy_text_is_one_short_line():
    explained(easy="가" * MAX_EASY_CHARS)
    for easy in ("", "   ", "가" * (MAX_EASY_CHARS + 1), "첫 줄\n둘째 줄"):
        with pytest.raises(InvalidExplanations, match="쉬운 설명"):
            explained(easy=easy)


def test_the_example_is_one_short_line():
    explained(example="가" * MAX_EXAMPLE_CHARS)
    for example in ("", "   ", "가" * (MAX_EXAMPLE_CHARS + 1), "첫 제목\n둘째 제목"):
        with pytest.raises(InvalidExplanations, match="예시"):
            explained(example=example)


@pytest.mark.parametrize("word", ADVICE_WORDS)
def test_an_explanation_with_an_advice_word_is_rejected(word):
    with pytest.raises(InvalidExplanations, match="투자 조언으로 읽힐 낱말"):
        explained(easy=f"계약을 맺었다는 소식이고 {word} 쪽입니다.")


@pytest.mark.parametrize("word", ADVICE_WORDS)
def test_an_example_with_an_advice_word_is_rejected(word):
    with pytest.raises(InvalidExplanations, match="투자 조언으로 읽힐 낱말"):
        explained(example=f"가나다, 계약 소식에 {word}")


def test_a_word_inside_another_word_does_not_block_a_plain_explanation():
    # "주요주주가"에는 "주가"가 들어 있다. 이 때문에 멀쩡한 설명이 막힌 적이 있어서 "주가"는 막는 낱말에서 뺐다.
    assert "주가" not in ADVICE_WORDS
    explained(easy="임원과 주요주주가 가진 주식 수가 바뀌었다는 소식입니다.")


# ── 출처를 어디까지 확인했나 ──────────────────────────────────────────────────

@pytest.mark.parametrize("check", [FULL, PARTIAL])
def test_saying_a_source_was_read_needs_a_source(check):
    explained(check=check, sources=(GUIDE,))
    with pytest.raises(InvalidExplanations, match="출처가 없습니다"):
        explained(check=check, sources=())


@pytest.mark.parametrize("check", [NOT_CHECKED, NOT_NEEDED])
def test_saying_no_source_was_read_must_not_list_a_source(check):
    explained(check=check)
    with pytest.raises(InvalidExplanations, match="출처가 있습니다"):
        explained(check=check, sources=(GUIDE,))


@pytest.mark.parametrize("check, sources", [(PARTIAL, (GUIDE,)), (NOT_CHECKED, ()), (NOT_NEEDED, ())])
def test_anything_short_of_fully_checked_needs_a_note(check, sources):
    with pytest.raises(InvalidExplanations, match="source_note"):
        explained(check=check, note="", sources=sources)
    explained(check=FULL, note="", sources=(GUIDE,))       # 다 확인했으면 적지 않아도 된다


def test_an_unknown_check_is_rejected():
    with pytest.raises(InvalidExplanations, match="source_check"):
        explained(check="checked")


def test_a_source_needs_a_name_and_a_secure_address():
    for name, url in [("", "https://example.org"), ("안내", "http://example.org"), ("안내", "example.org"), ("안내", "")]:
        with pytest.raises(InvalidExplanations):
            Source(name, url)


# ── 파일의 모양 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("old, new", [
    ("version = 1", "version = 0"),
    ("version = 1", 'extra = 1\nversion = 1'),
    ("sources_read_on = 2026-12-23", 'sources_read_on = "2026-12-23"'),
    ("sources_read_on = 2026-12-23", "sources_read_on = 2026-12-23T09:00:00"),
    ("sources_read_on = 2026-12-23", ""),
    ('source_check = "full"', ""),
    ('example = "가나다, 공급계약 체결"\n', ""),
    ('source_check = "full"', 'source_check = "full"\nscore = 1'),
    ('name = "공시 안내"', 'name = "공시 안내"\nread = true'),
    ('name = "공시 안내"\n', ""),
])
def test_a_file_of_the_wrong_shape_is_rejected(tmp_path, old, new):
    with pytest.raises(InvalidExplanations):
        load(tmp_path, changed(old, new))


def test_a_file_without_explanations_is_rejected(tmp_path):
    with pytest.raises(InvalidExplanations, match="하나 이상"):
        load(tmp_path, "version = 1\ncategory_version = 3\nsources_read_on = 2026-12-23\n")


def test_every_source_check_has_its_own_words_for_people():
    assert set(SOURCE_CHECK_NAMES) == set(SOURCE_CHECKS)
    assert len(set(SOURCE_CHECK_NAMES.values())) == len(SOURCE_CHECKS)
    assert all(name.strip() for name in SOURCE_CHECK_NAMES.values())


def test_the_words_for_each_source_check_say_what_was_read_and_what_was_not():
    assert SOURCE_CHECK_NAMES[FULL] == "설명의 내용을 모두 공식 출처에서 읽음"
    assert SOURCE_CHECK_NAMES[PARTIAL] == "일부만 공식 출처에서 읽음"
    assert SOURCE_CHECK_NAMES[NOT_CHECKED] == "공식 출처에서 확인하지 못함"
    assert SOURCE_CHECK_NAMES[NOT_NEEDED] == "이 프로젝트가 정한 범주라 공식 정의가 없음"
