import pytest

from kmec.domain.categories import (
    PARSE_FAIL,
    PARSE_FAIL_NAME,
    Category,
    CategorySet,
    InvalidCategories,
    NotACategory,
    UnknownCategory,
    category_key_of,
    load_categories,
)

A = Category("contract", "수주", "수주와 공급계약")
B = Category("other", "기타", "나머지")

GOOD_TOML = """
version = 3
fallback = "other"

[[category]]
key = "contract"
name = "수주"
description = "수주와 공급계약"

[[category]]
key = "other"
name = "기타"
description = "나머지"
"""


def write(tmp_path, text):
    path = tmp_path / "categories.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_reads_version_fallback_and_order(tmp_path):
    loaded = load_categories(write(tmp_path, GOOD_TOML))
    assert loaded.version == 3
    assert loaded.fallback == "other"
    assert loaded.keys == ("contract", "other")  # 파일에 적힌 순서 그대로
    assert loaded.get("contract").name == "수주"


def test_membership_and_lookup():
    categories = CategorySet(1, "other", (A, B))
    assert "contract" in categories
    assert "earnings" not in categories
    with pytest.raises(UnknownCategory):
        categories.get("earnings")


@pytest.mark.parametrize("version", [0, -1, "1", 1.0, True, None])
def test_version_must_be_a_positive_integer(version):
    with pytest.raises(InvalidCategories):
        CategorySet(version, "other", (A, B))


@pytest.mark.parametrize("categories", [
    (),                                                   # 없음
    (B,),                                                 # 하나뿐
    (A, Category("contract", "다른 이름", "설명"), B),     # 키가 겹침
    (A, Category("deal", "수주", "설명"), B),              # 이름이 겹침
    (Category("Contract", "수주", "설명"), B),             # 대문자
    (Category("1st", "수주", "설명"), B),                  # 숫자로 시작
    (Category("수주", "수주", "설명"), B),                 # 한글 키
    (Category(PARSE_FAIL, "읽기 실패", "설명"), B),        # 예약된 이름
    (Category("contract", " ", "설명"), B),               # 빈 이름
    (Category("contract", "수주", ""), B),                # 빈 설명
])
def test_invalid_category_lists_are_rejected(categories):
    with pytest.raises(InvalidCategories):
        CategorySet(1, "other", categories)


def test_fallback_must_be_one_of_the_categories():
    with pytest.raises(InvalidCategories):
        CategorySet(1, "etc", (A, B))


@pytest.mark.parametrize("text", [
    GOOD_TOML.replace("version = 3\n", ""),                       # version 없음
    GOOD_TOML.replace('fallback = "other"\n', ""),                # fallback 없음
    GOOD_TOML.replace('description = "나머지"\n', ""),             # 항목 빠짐
    GOOD_TOML + 'color = "red"\n',                                # 범주에 모르는 항목
    'extra = 1\n' + GOOD_TOML,                                    # 파일에 모르는 항목
    'version = 1\nfallback = "other"\ncategory = "contract"\n',   # 꼴이 다름
    'version = 1\nfallback = "other"\ncategory = [1, 2]\n',       # 꼴이 다름
])
def test_malformed_files_are_rejected(tmp_path, text):
    with pytest.raises(InvalidCategories):
        load_categories(write(tmp_path, text))


# ── 사람이 적은 범주 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("written, key", [("contract", "contract"), ("수주", "contract"), ("other", "other"),
                                          ("기타", "other")])
def test_a_category_can_be_written_by_key_or_by_name(written, key):
    assert category_key_of(written, CategorySet(3, "other", (A, B))) == key


@pytest.mark.parametrize("written", ["", "수", "수주와 공급계약", "CONTRACT", " 수주", PARSE_FAIL, "없는 범주"])
def test_what_is_neither_a_key_nor_a_name_is_refused_with_the_list(written):
    with pytest.raises(NotACategory) as error:
        category_key_of(written, CategorySet(3, "other", (A, B)))
    assert f"{written!r}" in str(error.value)
    assert "수주(contract), 기타(other)" in str(error.value)


def test_the_unread_answer_has_a_name_to_show():
    assert PARSE_FAIL_NAME == "답을 읽지 못함"
