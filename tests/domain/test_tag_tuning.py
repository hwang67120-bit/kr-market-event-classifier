"""미세 조정에 쓰는 글의 모양: 지시문, 물음, 답 적기와 읽기, 학습에 쓸 것과 떼어 둘 것 나누기."""
import pytest
from tag_fixtures import TAG_SET

from kmec.domain.tag_tuning import (
    NO_TAG,
    ReadAnswer,
    TuningExample,
    answer_for,
    instruction_for,
    question_for,
    read_answer,
    split_examples,
)
from kmec.domain.tags import Tag


def examples(count: int) -> list[TuningExample]:
    return [TuningExample(f"news:000001:{number:04d}", f"지어낸 제목 {number}", frozenset()) for number in range(count)]


# ── 지시문과 물음 ─────────────────────────────────────────────────────────────

def test_the_instruction_lists_every_upper_tag_with_its_description_in_order():
    lines = instruction_for(TAG_SET).splitlines()
    assert lines[2:4] == ["- 빛: 빛으로 전기를 만드는 일", "- 바람: 바람으로 전기를 만드는 일"]


def test_the_instruction_says_what_to_write_when_no_tag_fits():
    assert f"맞는 태그가 없으면 {NO_TAG}이라고 적습니다." in instruction_for(TAG_SET)


def test_the_instruction_names_no_detail_tag():
    instruction = instruction_for(TAG_SET)
    assert not any(detail in instruction for detail in ("지붕판", "들판", "날개"))


def test_the_question_is_the_title_on_one_line():
    assert question_for("가나전자, 지붕판 공장 증설") == "제목: 가나전자, 지붕판 공장 증설"


# ── 답 적기 ───────────────────────────────────────────────────────────────────

def test_tags_are_written_in_the_order_of_the_tag_set_whatever_order_they_came_in():
    assert answer_for(["바람", "빛"], TAG_SET) == "빛, 바람"
    assert answer_for(frozenset({"바람"}), TAG_SET) == "바람"


def test_no_tag_is_written_as_the_no_tag_word():
    assert answer_for([], TAG_SET) == NO_TAG == "없음"


def test_writing_a_tag_that_is_not_in_the_tag_set_is_an_error():
    with pytest.raises(ValueError, match="태그 묶음에 없는 상위 태그"):
        answer_for(["빛", "물"], TAG_SET)


# ── 답 읽기 ───────────────────────────────────────────────────────────────────

def test_a_written_answer_is_read_back_as_the_same_tags():
    for uppers in ([], ["빛"], ["바람"], ["빛", "바람"]):
        read = read_answer(answer_for(uppers, TAG_SET), TAG_SET)
        assert read == ReadAnswer(frozenset(Tag(upper) for upper in uppers), ())
        assert read.is_clean


def test_blanks_and_line_ends_around_names_do_not_matter():
    assert read_answer("  빛 ,바람\n", TAG_SET).tags == {Tag("빛"), Tag("바람")}


def test_a_name_that_is_not_in_the_tag_set_is_dropped_and_kept_apart():
    read = read_answer("빛, 물", TAG_SET)
    assert (read.tags, read.not_tags, read.is_clean) == ({Tag("빛")}, ("물",), False)


def test_a_detail_tag_name_is_not_taken_as_a_tag():
    assert read_answer("지붕판", TAG_SET) == ReadAnswer(frozenset(), ("지붕판",))


def test_an_empty_answer_has_no_tag_and_is_not_clean():
    read = read_answer("", TAG_SET)
    assert (read.tags, read.not_tags, read.is_clean) == (frozenset(), ("",), False)


def test_the_no_tag_word_beside_a_tag_is_not_clean():
    read = read_answer("빛, 없음", TAG_SET)
    assert (read.tags, read.not_tags) == ({Tag("빛")}, ("없음",))


def test_a_sentence_is_not_read_as_a_tag():
    assert read_answer("이 제목은 빛에 관한 것입니다", TAG_SET).tags == frozenset()


# ── 나누기 ────────────────────────────────────────────────────────────────────

def test_every_example_goes_to_exactly_one_side():
    training, held_out = split_examples(examples(20), 6)
    assert (len(training), len(held_out)) == (14, 6)
    assert {example.doc_id for example in training} | {example.doc_id for example in held_out} \
        == {example.doc_id for example in examples(20)}
    assert not {example.doc_id for example in training} & {example.doc_id for example in held_out}


def test_the_same_examples_are_split_the_same_way_whatever_order_they_came_in():
    forward, backward = split_examples(examples(20), 6), split_examples(examples(20)[::-1], 6)
    assert forward == backward


def test_the_split_does_not_follow_the_order_of_the_document_numbers():
    _, held_out = split_examples(examples(20), 6)
    assert [example.doc_id for example in held_out] != [example.doc_id for example in examples(20)[:6]]


def test_the_held_out_ones_are_those_whose_fingerprints_come_first():
    """고정한 값. 나누는 방법이 바뀌면 떼어 둔 제목이 달라져, 이미 잰 숫자와 견줄 수 없게 된다."""
    _, held_out = split_examples(examples(20), 3)
    assert [example.doc_id for example in held_out] == ["news:000001:0018", "news:000001:0015",
                                                        "news:000001:0002"]


@pytest.mark.parametrize("count", [0, -1, 20, 21])
def test_holding_out_none_or_all_is_an_error(count):
    with pytest.raises(ValueError, match="떼어 둘 수"):
        split_examples(examples(20), count)
