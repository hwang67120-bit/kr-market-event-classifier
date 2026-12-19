import pytest

from kmec.domain.real_title_traps import (
    SEEN,
    UNDECIDED,
    UNSEEN,
    InvalidRealTitleTraps,
    RealTitleTrap,
    load_real_title_traps,
    require_answers_in,
)

# 아래 문서 번호와 칸은 모두 시험용으로 지어낸 것이다.
GOOD = '''
themes_from_traps = 9

[[groups]]
part = "seen"
answer = "관계없음"
doc_ids = ["news:000001:aaaa", "news:000001:bbbb"]

[[groups]]
part = "unseen"
answer = "햇빛"
doc_ids = ["news:000001:cccc"]

[[groups]]
part = "unseen"
answer = "undecided"
doc_ids = ["news:000001:dddd"]
'''
CHOICES = ("햇빛", "바람", "관계없음")


def write(tmp_path, text):
    path = tmp_path / "real_title_traps_9.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_traps_are_read_in_the_written_order(tmp_path):
    trap_set = load_real_title_traps(write(tmp_path, GOOD))
    assert trap_set.themes_from_traps == 9
    assert trap_set.traps == (
        RealTitleTrap("news:000001:aaaa", SEEN, "관계없음"),
        RealTitleTrap("news:000001:bbbb", SEEN, "관계없음"),
        RealTitleTrap("news:000001:cccc", UNSEEN, "햇빛"),
        RealTitleTrap("news:000001:dddd", UNSEEN, UNDECIDED),
    )


def test_traps_are_split_into_the_two_parts(tmp_path):
    trap_set = load_real_title_traps(write(tmp_path, GOOD))
    assert [trap.doc_id[-4:] for trap in trap_set.of_part(SEEN)] == ["aaaa", "bbbb"]
    assert [trap.doc_id[-4:] for trap in trap_set.of_part(UNSEEN)] == ["cccc", "dddd"]


def test_answers_are_listed_once_in_the_order_they_first_appear(tmp_path):
    assert load_real_title_traps(write(tmp_path, GOOD)).answers == ("관계없음", "햇빛", UNDECIDED)


@pytest.mark.parametrize("answer, decided", [("햇빛", True), ("관계없음", True), (UNDECIDED, False)])
def test_only_an_undecided_trap_has_no_right_answer(answer, decided):
    assert RealTitleTrap("news:000001:aaaa", SEEN, answer).is_decided is decided


def test_answers_that_are_buckets_or_undecided_are_accepted(tmp_path):
    require_answers_in(load_real_title_traps(write(tmp_path, GOOD)), CHOICES)


def test_an_answer_that_is_not_a_bucket_is_rejected(tmp_path):
    trap_set = load_real_title_traps(write(tmp_path, GOOD.replace('answer = "햇빛"', 'answer = "불"')))
    with pytest.raises(InvalidRealTitleTraps, match="칸에 없는 정답"):
        require_answers_in(trap_set, CHOICES)


@pytest.mark.parametrize("old, new", [
    ("themes_from_traps = 9\n", ""),                                         # 칸을 읽어 올 번호 없음
    ("themes_from_traps = 9", "themes_from_traps = 0"),
    ("themes_from_traps = 9", 'themes_from_traps = "9"'),
    ("themes_from_traps = 9", "themes_from_traps = true"),
    ("themes_from_traps = 9", 'themes_from_traps = 9\nnote = "모르는 항목"'),
    ('part = "unseen"\nanswer = "햇빛"', 'part = "later"\nanswer = "햇빛"'),   # 모르는 쪽
    ('answer = "햇빛"', 'answer = ""'),
    ('answer = "햇빛"', 'answer = " 햇빛"'),
    ('answer = "햇빛"', 'answer = "햇빛"\nkind = "모르는 항목"'),
    ('answer = "햇빛"\n', ""),                                                # answer 없음
    ('doc_ids = ["news:000001:cccc"]', "doc_ids = []"),
    ('doc_ids = ["news:000001:cccc"]', 'doc_ids = "news:000001:cccc"'),
    ('doc_ids = ["news:000001:cccc"]', 'doc_ids = [""]'),
    ('doc_ids = ["news:000001:cccc"]', "doc_ids = [3]"),
    ('doc_ids = ["news:000001:cccc"]', 'doc_ids = ["news:000001:aaaa"]'),    # 같은 문서가 두 번
])
def test_broken_files_are_rejected(tmp_path, old, new):
    assert old in GOOD
    with pytest.raises(InvalidRealTitleTraps):
        load_real_title_traps(write(tmp_path, GOOD.replace(old, new, 1)))


def test_a_file_without_groups_is_rejected(tmp_path):
    with pytest.raises(InvalidRealTitleTraps):
        load_real_title_traps(write(tmp_path, "themes_from_traps = 9\ngroups = []\n"))
