import pytest

from kmec.domain.theme_traps import (
    DROP,
    KEEP,
    UNDECIDED,
    InvalidThemeTraps,
    ThemeTrap,
    load_theme_traps,
)
from kmec.domain.themes import ThemeBucket

# 아래 칸과 제목은 모두 시험용으로 지어낸 것이다.
GOOD = '''
target = "햇빛"
target_words = ["햇빛", "볕"]

[[themes]]
name = "햇빛"
description = "햇빛으로 전기를 만드는 일"

[[themes]]
name = "바람"
description = "바람으로 전기를 만드는 일"

[[groups]]
kind = "이름이 든 제목"
expect = "keep"
titles = ["가나다, 햇빛 발전소 준공", " 앞에 빈칸이 있는 햇빛 제목"]

[[groups]]
kind = "옆 테마"
expect = "drop"
titles = ["라마바, 바람 발전기 수출"]

[[groups]]
kind = "둘 다 나온 제목"
expect = "undecided"
titles = ["햇빛·바람 함께 짓는다"]
'''


def write(tmp_path, text):
    path = tmp_path / "theme_traps_9.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_traps_are_read_in_the_written_order(tmp_path):
    trap_set = load_theme_traps(write(tmp_path, GOOD))
    assert trap_set.traps == (
        ThemeTrap("가나다, 햇빛 발전소 준공", "이름이 든 제목", KEEP),
        ThemeTrap(" 앞에 빈칸이 있는 햇빛 제목", "이름이 든 제목", KEEP),   # 제목은 다듬지 않는다
        ThemeTrap("라마바, 바람 발전기 수출", "옆 테마", DROP),
        ThemeTrap("햇빛·바람 함께 짓는다", "둘 다 나온 제목", UNDECIDED),
    )


def test_the_target_and_its_siblings_come_from_the_group(tmp_path):
    trap_set = load_theme_traps(write(tmp_path, GOOD))
    assert (trap_set.target, trap_set.target_words) == ("햇빛", ("햇빛", "볕"))
    assert trap_set.group.names == ("햇빛", "바람")
    assert trap_set.target_bucket == ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일")
    assert trap_set.sibling_buckets == (ThemeBucket("바람", "바람으로 전기를 만드는 일"),)


def test_traps_are_counted_by_their_expected_answer(tmp_path):
    trap_set = load_theme_traps(write(tmp_path, GOOD))
    assert [trap_set.count(expect) for expect in (KEEP, DROP, UNDECIDED)] == [2, 1, 1]


@pytest.mark.parametrize("expect, decided, kept", [(KEEP, True, True), (DROP, True, False),
                                                    (UNDECIDED, False, False)])
def test_only_decided_traps_have_a_right_answer(expect, decided, kept):
    trap = ThemeTrap("제목", "종류", expect)
    assert (trap.is_decided, trap.should_be_kept) == (decided, kept)


@pytest.mark.parametrize("old, new", [
    ('target = "햇빛"', 'target = "불"'),                         # 칸에 없는 테마
    ('target = "햇빛"\n', ""),                                    # target 없음
    ('target_words = ["햇빛", "볕"]', "target_words = []"),
    ('target_words = ["햇빛", "볕"]', 'target_words = ["햇빛", ""]'),
    ('target_words = ["햇빛", "볕"]', 'target_words = "햇빛"'),
    ('target = "햇빛"', 'target = "햇빛"\nnote = "모르는 항목"'),
    ('description = "바람으로 전기를 만드는 일"', 'description = ""'),
    ('name = "바람"', 'name = "햇빛"'),                           # 이름이 같은 칸
    ('name = "바람"', 'name = "바람"\ncolor = "파랑"'),            # 칸에 모르는 항목
    ('expect = "drop"', 'expect = "maybe"'),
    ('kind = "옆 테마"', 'kind = " "'),
    ('kind = "옆 테마"\n', ""),                                   # kind 없음
    ('titles = ["라마바, 바람 발전기 수출"]', "titles = []"),
    ('titles = ["라마바, 바람 발전기 수출"]', 'titles = [""]'),
    ('titles = ["라마바, 바람 발전기 수출"]', "titles = [3]"),
    ('titles = ["라마바, 바람 발전기 수출"]', 'titles = ["가나다, 햇빛 발전소 준공"]'),   # 같은 제목이 두 번
])
def test_a_wrong_file_is_rejected(tmp_path, old, new):
    assert old in GOOD
    with pytest.raises(InvalidThemeTraps):
        load_theme_traps(write(tmp_path, GOOD.replace(old, new)))


def test_a_file_with_one_bucket_is_rejected_with_the_reason(tmp_path):
    one_bucket = GOOD.replace('[[themes]]\nname = "바람"\ndescription = "바람으로 전기를 만드는 일"\n', "")
    with pytest.raises(InvalidThemeTraps, match="2개 이상"):
        load_theme_traps(write(tmp_path, one_bucket))


def test_a_file_without_groups_is_rejected(tmp_path):
    with pytest.raises(InvalidThemeTraps):
        load_theme_traps(write(tmp_path, GOOD.split("[[groups]]")[0]))
