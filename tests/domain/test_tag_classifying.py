"""분류 모델을 학습할 때 쓰는 자료의 모양과 나누는 법. 제목은 모두 시험용으로 지어낸 것이다."""
import hashlib
from datetime import date

import pytest

from kmec.domain.tag_classifying import (
    LabeledTitle,
    in_fixed_order,
    one_per_title,
    split_by_day,
    tags_over,
    title_key,
    without_titles,
)
from kmec.domain.tags import Tag

MONDAY, TUESDAY, WEDNESDAY = date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)


def title(number: int, day: date) -> LabeledTitle:
    return LabeledTitle(f"doc-{number}", f"제목 {number}", day, frozenset(), frozenset())


def test_a_tag_cannot_be_both_wanted_and_either():
    with pytest.raises(ValueError, match="wanted와 either"):
        LabeledTitle("doc-1", "제목", MONDAY, frozenset({"빛"}), frozenset({"빛", "바람"}))


def test_titles_of_one_day_stay_together_and_days_come_in_order():
    titles = [title(1, TUESDAY), title(2, MONDAY), title(3, TUESDAY), title(4, WEDNESDAY), title(5, MONDAY)]
    days = split_by_day(titles)
    assert [[item.doc_id for item in day] for day in days] == [["doc-2", "doc-5"], ["doc-1", "doc-3"], ["doc-4"]]


def test_every_title_lands_in_exactly_one_day():
    titles = [title(number, (MONDAY, TUESDAY, WEDNESDAY)[number % 3]) for number in range(20)]
    assert sorted(item.doc_id for day in split_by_day(titles) for item in day) == sorted(t.doc_id for t in titles)


def test_one_day_cannot_be_split():
    with pytest.raises(ValueError, match="이틀 이상"):
        split_by_day([title(1, MONDAY), title(2, MONDAY)])


def test_the_fixed_order_does_not_depend_on_the_order_given():
    titles = [title(number, MONDAY) for number in range(30)]
    ordered = in_fixed_order(titles)
    assert in_fixed_order(list(reversed(titles))) == ordered
    assert ordered == sorted(titles, key=lambda item: hashlib.sha256(item.doc_id.encode("utf-8")).hexdigest())
    assert ordered != sorted(titles, key=lambda item: item.doc_id)      # 문서 번호 순서가 아니라 뒤섞인 순서다


def test_a_score_equal_to_the_threshold_gets_the_tag():
    scores = {"빛": 0.5, "바람": 0.49, "물": 0.9}
    assert tags_over(scores, 0.5) == frozenset({Tag("빛"), Tag("물")})


def test_no_tag_when_every_score_is_below_the_threshold():
    assert tags_over({"빛": 0.1, "바람": 0.2}, 0.3) == frozenset()


# ── 글이 같은 제목 ────────────────────────────────────────────────────────────

def _title(number: int, title: str, wanted=()) -> LabeledTitle:
    return LabeledTitle(f"news:000001:{number}", title, date(2026, 1, 5), frozenset(wanted), frozenset())


def test_the_title_key_ignores_only_how_blanks_are_typed():
    assert title_key("  가나다,  새 과자   출시 ") == "가나다, 새 과자 출시"
    assert title_key("가나다, 새 과자 출시") != title_key("가나다,새 과자 출시")
    assert title_key("ABC 출시") != title_key("abc 출시")


def test_one_per_title_keeps_the_first_of_the_same_title():
    first, again, other = _title(1, "가나다, 새 과자 출시"), _title(2, "가나다,  새 과자 출시", ["바이오"]), _title(3, "임원 인사")
    assert one_per_title([first, again, other]) == [first, other]
    assert one_per_title([again, first]) == [again]
    assert one_per_title([]) == []


def test_without_titles_drops_the_unwanted_ones_whatever_their_blanks():
    kept, dropped = _title(1, "임원 인사"), _title(2, " 타파,  반도체 증산")
    assert without_titles([kept, dropped], {title_key("타파, 반도체 증산")}) == [kept]
    assert without_titles([kept, dropped], set()) == [kept, dropped]
