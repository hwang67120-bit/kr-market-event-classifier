import pytest

from kmec.domain.themes import UNRELATED_BUCKET, InvalidThemes, ThemeBucket, ThemeGroup

# 아래 칸은 모두 시험용으로 지어낸 것이다.
SUN = ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일")
WIND = ThemeBucket("바람", "바람으로 전기를 만드는 일")
WATER = ThemeBucket("물", "물로 전기를 만드는 일")
GROUP = ThemeGroup((SUN, WIND, WATER))


def test_a_group_keeps_its_buckets_in_the_written_order():
    assert GROUP.names == ("햇빛", "바람", "물")


def test_a_title_can_also_go_to_the_unrelated_bucket():
    assert GROUP.choices == ("햇빛", "바람", "물", UNRELATED_BUCKET)


def test_a_bucket_is_found_by_its_name():
    assert GROUP.bucket("바람") is WIND


def test_siblings_are_the_other_buckets_of_the_group():
    assert GROUP.siblings_of("바람") == (SUN, WATER)


@pytest.mark.parametrize("ask", [GROUP.bucket, GROUP.siblings_of])
def test_a_name_outside_the_group_is_an_error(ask):
    with pytest.raises(InvalidThemes, match="묶음에 없는 칸"):
        ask("불")


@pytest.mark.parametrize("name, description", [
    ("", "설명"), ("햇빛", ""), (" 햇빛", "설명"), ("햇빛", "설명 "), ("햇\n빛", "설명"),
    ("햇빛", "첫 줄\n둘째 줄"),      # 프롬프트에 한 줄로 들어가야 한다
    (3, "설명"), ("햇빛", None),
])
def test_a_bucket_needs_a_one_line_name_and_description(name, description):
    with pytest.raises(InvalidThemes):
        ThemeBucket(name, description)


def test_the_unrelated_bucket_cannot_be_declared_as_a_theme():
    with pytest.raises(InvalidThemes, match="칸 이름으로 쓸 수 없습니다"):
        ThemeBucket(UNRELATED_BUCKET, "아무것도 아닌 것")


def test_a_group_needs_at_least_two_buckets():
    with pytest.raises(InvalidThemes, match="2개 이상"):
        ThemeGroup((SUN,))


def test_a_group_cannot_hold_two_buckets_of_one_name():
    with pytest.raises(InvalidThemes, match="이름이 같은 칸"):
        ThemeGroup((SUN, WIND, ThemeBucket("햇빛", "다른 설명")))
