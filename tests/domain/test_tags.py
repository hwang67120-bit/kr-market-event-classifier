"""태그 설정 읽기. 시험용 태그와 낱말은 지어낸 것이다."""
from pathlib import Path

import pytest
from tag_fixtures import TAG_SET, TAGS_TEXT

from kmec.domain.tags import TAG_METHODS, UPPER_ONLY, InvalidTags, Tag, load_tags, merged_tags, uppers_of, word_pattern

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOF, FIELD, BLADE = Tag("빛", "지붕판"), Tag("빛", "들판"), Tag("바람", "날개")


def load(tmp_path, text=TAGS_TEXT):
    path = tmp_path / "tags.toml"
    path.write_text(text, encoding="utf-8")
    return load_tags(path)


def test_the_file_is_read_in_the_written_order(tmp_path):
    tag_set = load(tmp_path)
    assert tag_set == TAG_SET
    assert tag_set.upper_names == ("빛", "바람")
    assert tag_set.all_tags == (ROOF, FIELD, BLADE)
    assert tag_set.upper("빛").detail_names == ("지붕판", "들판")


def test_a_tag_is_written_as_upper_slash_detail():
    assert (str(ROOF), str(Tag("빛"))) == ("빛/지붕판", "빛")
    assert Tag("빛").detail == UPPER_ONLY
    assert TAG_SET.parse("빛/지붕판") == ROOF and TAG_SET.parse("바람") == Tag("바람")
    assert uppers_of({ROOF, FIELD, BLADE}) == {"빛", "바람"}


@pytest.mark.parametrize("text", ["없는태그", "빛/날개", "빛/없는세부", "/지붕판", ""])
def test_a_tag_not_in_the_set_is_refused(text):
    with pytest.raises(InvalidTags):
        TAG_SET.parse(text)


def test_has_knows_upper_only_tags_too():
    assert TAG_SET.has(ROOF) and TAG_SET.has(Tag("빛"))
    assert not TAG_SET.has(Tag("빛", "날개")) and not TAG_SET.has(Tag("물"))


def test_definition_of_gives_the_name_and_description_asked_about():
    assert TAG_SET.definition_of(ROOF).description == "지붕에 얹는 판"
    assert TAG_SET.definition_of(Tag("바람")).description == "바람으로 전기를 만드는 일"
    with pytest.raises(InvalidTags):
        TAG_SET.definition_of(Tag("빛", "날개"))


# ── 두 쪽이 붙인 태그 합치기 ──────────────────────────────────────────────────

def test_merged_tags_keep_everything_either_side_gave():
    assert merged_tags(frozenset({ROOF}), frozenset({BLADE})) == {ROOF, BLADE}
    assert merged_tags(frozenset({ROOF}), frozenset({FIELD})) == {ROOF, FIELD}          # 같은 상위의 세부 둘
    assert merged_tags(frozenset({ROOF}), frozenset()) == {ROOF}
    assert merged_tags(frozenset(), frozenset()) == frozenset()


def test_merged_tags_drop_an_upper_alone_when_a_detail_under_it_is_there():
    assert merged_tags(frozenset({Tag("빛")}), frozenset({ROOF})) == {ROOF}
    assert merged_tags(frozenset({ROOF}), frozenset({Tag("빛")})) == {ROOF}
    assert merged_tags(frozenset({Tag("빛")}), frozenset({BLADE})) == {Tag("빛"), BLADE}  # 다른 상위의 세부는 상관없다
    assert merged_tags(frozenset({Tag("빛")}), frozenset({Tag("빛")})) == {Tag("빛")}


# ── 낱말로 태그 찾기 ──────────────────────────────────────────────────────────

def test_the_words_fingerprint_changes_with_any_word_and_the_tag_fingerprint_does_not(tmp_path):
    same = load(tmp_path, TAGS_TEXT)
    other_word = load(tmp_path, TAGS_TEXT.replace('words = ["들판"]', 'words = ["들판", "벌판"]'))
    other_upper_word = load(tmp_path, TAGS_TEXT.replace('words = ["바람"]', 'words = ["바람결"]'))
    assert same.words_fingerprint == TAG_SET.words_fingerprint and len(same.words_fingerprint) == 12
    assert other_word.words_fingerprint != same.words_fingerprint
    assert other_upper_word.words_fingerprint != same.words_fingerprint
    assert other_word.fingerprint == other_upper_word.fingerprint == same.fingerprint    # 태그는 그대로다


def test_words_of_a_detail_name_the_detail_and_words_of_an_upper_name_the_upper_only():
    assert TAG_SET.tags_named_in("가나다, 지붕판 공장 준공") == {ROOF}
    assert TAG_SET.tags_named_in("가나다, 빛 사업 진출") == {Tag("빛")}
    assert TAG_SET.tags_named_in("지붕판과 들판, 그리고 날개") == {ROOF, FIELD, BLADE}     # 여러 개가 함께 나온다
    assert TAG_SET.tags_named_in("가나다, 신제품 과자 출시") == frozenset()


def test_the_upper_only_tag_is_not_added_when_a_detail_of_it_is_named():
    assert TAG_SET.tags_named_in("빛으로 만든 지붕판") == {ROOF}


def test_an_ascii_word_is_found_only_as_a_whole_word_in_any_case():
    assert TAG_SET.tags_named_in("가나다, roof 사업") == {ROOF}
    assert TAG_SET.tags_named_in("가나다 ROOF용 부품") == {ROOF}          # 뒤에 한글이 붙는 것은 된다
    assert TAG_SET.tags_named_in("가나다, ROOFTOP 카페 개점") == frozenset()
    assert TAG_SET.tags_named_in("가나다, PROOF 발표") == frozenset()


def test_a_korean_word_is_found_anywhere_because_particles_follow_it():
    assert word_pattern("날개").search("날개를 달았다")
    assert word_pattern("AI 서버").search("ai 서버 증설") and not word_pattern("EV").search("REVIEW")


# ── 지문 ──────────────────────────────────────────────────────────────────────

def test_the_fingerprint_follows_names_and_descriptions_but_not_words(tmp_path):
    same_with_other_words = load(tmp_path, TAGS_TEXT.replace('words = ["들판"]', 'words = ["들판", "벌판"]'))
    other_description = load(tmp_path, TAGS_TEXT.replace("들에 세우는 판", "들에 세우는 큰 판"))
    assert same_with_other_words.fingerprint == TAG_SET.fingerprint
    assert other_description.fingerprint != TAG_SET.fingerprint
    assert len(TAG_SET.fingerprint) == 12


# ── 맞지 않는 파일 ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("wrong", [
    TAGS_TEXT.replace('name = "날개"', 'name = "지붕판"'),                 # 세부 태그끼리 이름이 겹침
    TAGS_TEXT.replace('name = "날개"', 'name = "빛"'),                     # 상위 태그와 세부 태그의 이름이 겹침
    TAGS_TEXT.replace('name = "날개"', 'name = "날/개"'),                  # 이름에 가르는 글자
    TAGS_TEXT.replace('words = ["날개"]', 'words = []'),                   # 낱말 없음
    TAGS_TEXT.replace('words = ["날개"]', 'words = ["날개", "날개"]'),      # 같은 낱말 두 번
    TAGS_TEXT.replace('description = "바람을 받는 날개"', 'description = ""'),
    TAGS_TEXT.replace('description = "바람을 받는 날개"\n', ''),          # 빠진 항목
    TAGS_TEXT.split("[[uppers]]\nname = \"바람\"")[0],                    # 상위 태그가 하나뿐
    TAGS_TEXT.split('[[uppers.details]]\nname = "날개"')[0],              # 세부 태그가 없는 상위 태그
    TAGS_TEXT.replace("version = 1", "version = 0"),
    TAGS_TEXT + '\nextra = 1\n',
    "이것은 toml이 아니다 [",
])
def test_a_wrong_file_is_refused(tmp_path, wrong):
    with pytest.raises(InvalidTags):
        load(tmp_path, wrong)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(InvalidTags):
        load_tags(tmp_path / "none.toml")


# ── 저장소에 실제로 들어 있는 태그 ────────────────────────────────────────────

def test_the_real_tags_load_and_have_twelve_uppers():
    tag_set = load_tags(REPO_ROOT / "configs" / "tags.toml")
    assert len(tag_set.uppers) == 12 and len(tag_set.all_tags) >= 40
    assert TAG_METHODS == ("A", "B", "C", "D", "E", "F")


def test_the_real_words_find_two_tags_in_a_title_about_two_things():
    """지어낸 제목: 한 제목이 두 산업을 함께 다루면 태그도 둘이 나온다."""
    tag_set = load_tags(REPO_ROOT / "configs" / "tags.toml")
    found = tag_set.tags_named_in("가나다상사, 새 데이터센터에 태양광 발전 설비 짓는다")
    assert found == {Tag("AI·데이터센터", "데이터센터"), Tag("에너지", "태양광")}
    assert tag_set.tags_named_in("라마바중공업, LNG선 2척 수주") >= {Tag("조선", "LNG선")}
