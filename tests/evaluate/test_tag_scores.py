"""태그 점수 세기."""
import pytest

from kmec.domain.tag_answers import TagAnswer
from kmec.domain.tags import Tag
from kmec.evaluate.tag_scores import (
    Counts,
    PairedHits,
    detail_counts,
    paired_upper_hits,
    same_answer_share,
    score_tags,
    upper_counts,
    upper_counts_by_tag,
)

ROOF, FIELD, BLADE, DAM = Tag("빛", "지붕판"), Tag("빛", "들판"), Tag("바람", "날개"), Tag("물", "둑")


def answer(doc_id="a", required=(), allowed=()):
    return TagAnswer(doc_id, frozenset(required), frozenset(allowed), ("other",))


def test_precision_recall_and_f1():
    counts = Counts(hit=3, missed=1, wrong=2)
    assert (counts.precision, counts.recall) == (0.6, 0.75)
    assert counts.f1 == pytest.approx(2 * 0.6 * 0.75 / 1.35)
    assert Counts(hit=1) + Counts(missed=2, wrong=3) == Counts(1, 2, 3)


def test_shares_are_none_when_there_is_nothing_to_divide_by():
    assert (Counts().precision, Counts().recall, Counts().f1) == (None, None, None)
    assert Counts(missed=2).precision is None and Counts(missed=2).recall == 0.0
    assert Counts(missed=1, wrong=1).f1 is None            # 정밀도와 재현율이 모두 0


def test_upper_counts_look_only_at_the_upper_tag():
    wanted = answer(required=[ROOF, BLADE], allowed=[DAM])
    assert upper_counts(wanted, frozenset({FIELD})) == Counts(hit=1, missed=1)        # 세부가 달라도 상위가 같으면 맞음
    assert upper_counts(wanted, frozenset({Tag("빛"), Tag("물")})) == Counts(hit=1, missed=1)   # 붙어도 되는 것은 세지 않음
    assert upper_counts(wanted, frozenset({Tag("불")})) == Counts(missed=2, wrong=1)
    assert upper_counts(answer(), frozenset()) == Counts()


def test_detail_counts_ignore_upper_only_tags():
    wanted = answer(required=[ROOF, Tag("바람")], allowed=[FIELD])
    assert detail_counts(wanted, frozenset({ROOF, FIELD, Tag("바람")})) == Counts(hit=1)
    assert detail_counts(wanted, frozenset({BLADE})) == Counts(missed=1, wrong=1)     # 정답은 상위만인데 세부를 붙임
    assert detail_counts(wanted, frozenset({Tag("빛")})) == Counts(missed=1)


def test_score_counts_titles_missed_and_titles_wrongly_tagged():
    answers = [answer("a", required=[ROOF]), answer("b", required=[BLADE]), answer("c"), answer("d", allowed=[DAM])]
    tags_by_doc = {"a": frozenset({ROOF}), "c": frozenset({BLADE}), "d": frozenset({DAM})}   # b 에는 붙인 것이 없다
    score = score_tags(answers, tags_by_doc)
    assert score.upper == Counts(hit=1, missed=1, wrong=1)
    assert score.detail == Counts(hit=1, missed=1, wrong=1)
    assert (score.titles, score.titles_to_find, score.titles_missed, score.titles_wrong) == (4, 2, 1, 1)


def test_same_answer_share_compares_two_runs():
    first = {"a": frozenset({ROOF}), "b": frozenset(), "c": frozenset({BLADE})}
    second = {"a": frozenset({ROOF}), "b": frozenset({FIELD}), "c": frozenset({BLADE})}
    assert same_answer_share(first, second) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        same_answer_share({}, second)


# ── 상위 태그마다 세기 ────────────────────────────────────────────────────────

def test_counts_by_tag_split_the_upper_counts_by_tag_name():
    answers = [answer("a", required=[ROOF, BLADE]), answer("b", required=[FIELD], allowed=[DAM]), answer("c")]
    given = {"a": frozenset({FIELD}), "b": frozenset({ROOF, DAM, BLADE}), "c": frozenset({BLADE, DAM})}
    by_tag = upper_counts_by_tag(answers, given)
    assert by_tag == {"빛": Counts(hit=2), "바람": Counts(missed=1, wrong=2), "물": Counts(wrong=1)}
    total = Counts()
    for counts in by_tag.values():
        total += counts
    assert total == score_tags(answers, given).upper          # 더하면 전체를 센 것과 같다


def test_counts_by_tag_leave_out_tags_that_never_came_up_and_treat_a_missing_document_as_no_tags():
    answers = [answer("a", required=[ROOF]), answer("b", allowed=[DAM])]
    assert upper_counts_by_tag(answers, {"b": frozenset({DAM})}) == {"빛": Counts(missed=1)}
    assert upper_counts_by_tag([], {"a": frozenset({ROOF})}) == {}


# ── 두 방식을 짝지어 세기 ─────────────────────────────────────────────────────

def test_paired_hits_count_each_required_upper_tag_once_by_who_found_it():
    answers = [answer("a", required=[ROOF, BLADE]), answer("b", required=[DAM]), answer("c", required=[BLADE]),
               answer("d", required=[ROOF])]
    first = {"a": frozenset({FIELD, BLADE}), "b": frozenset(), "c": frozenset({BLADE}), "d": frozenset({DAM})}
    second = {"a": frozenset({ROOF}), "b": frozenset({DAM}), "c": frozenset({BLADE})}
    assert paired_upper_hits(answers, first, second) == PairedHits(both=2, only_first=1, only_second=1, neither=1)
    assert paired_upper_hits(answers, second, first) == PairedHits(both=2, only_first=1, only_second=1, neither=1)


def test_paired_hits_look_at_required_tags_only_and_tell_the_two_sides_apart():
    answers = [answer("a", required=[ROOF], allowed=[DAM]), answer("b")]
    first = {"a": frozenset({ROOF, DAM}), "b": frozenset({BLADE})}
    assert paired_upper_hits(answers, first, {}) == PairedHits(only_first=1)
    assert paired_upper_hits(answers, {}, first) == PairedHits(only_second=1)
    assert paired_upper_hits([], first, first) == PairedHits()
