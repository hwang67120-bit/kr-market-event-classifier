"""태그를 붙이는 설계들이 제목 하나의 태그를 어떻게 정하는가. 태그와 점수는 모두 시험용으로 지어낸 것이다."""
import pytest

from kmec.domain.tag_designs import (
    DESIGN_KINDS,
    MEAN,
    NGRAM,
    NGRAM_LLM,
    NGRAM_WORDS,
    VECTOR,
    TagDesign,
    TitleSignals,
    mean_scores,
    upper_only,
)
from kmec.domain.tags import Tag

LIGHT, WIND, WAVE = Tag("빛"), Tag("바람"), Tag("물결")


def signals(ngram: dict, vector: dict | None = None, words=(), llm=()) -> TitleSignals:
    return TitleSignals(ngram, ngram if vector is None else vector, frozenset(words), frozenset(llm))


def test_upper_only_drops_the_detail_and_merges_what_becomes_the_same():
    assert upper_only({Tag("빛", "지붕판"), Tag("빛", "들판"), Tag("바람")}) == {LIGHT, WIND}
    assert upper_only(set()) == frozenset()


def test_mean_scores_adds_half_of_each():
    assert mean_scores({"빛": 0.5, "바람": 0.0}, {"빛": 0.25, "바람": 1.0}) == {"빛": 0.375, "바람": 0.5}


def test_mean_scores_refuses_different_tag_names():
    with pytest.raises(ValueError, match="물결"):
        mean_scores({"빛": 0.5}, {"빛": 0.5, "물결": 0.1})


def test_each_plain_design_reads_its_own_scores():
    seen = signals({"빛": 0.5, "바람": 0.25}, {"빛": 0.25, "바람": 0.5}, words=[WAVE], llm=[WAVE])
    assert TagDesign(NGRAM, 0.5).tags(seen) == {LIGHT}
    assert TagDesign(VECTOR, 0.5).tags(seen) == {WIND}
    assert TagDesign(MEAN, 0.375).tags(seen) == {LIGHT, WIND}      # 평균은 둘 다 0.375
    assert TagDesign(MEAN, 0.5).tags(seen) == frozenset()


def test_a_score_equal_to_the_threshold_is_attached():
    assert TagDesign(NGRAM, 0.25).tags(signals({"빛": 0.25, "바람": 0.125})) == {LIGHT}


def test_only_the_words_design_adds_what_the_word_rule_attached():
    seen = signals({"빛": 0.5, "바람": 0.0}, words=[WIND], llm=[WAVE])
    assert TagDesign(NGRAM_WORDS, 0.5).tags(seen) == {LIGHT, WIND}
    assert TagDesign(NGRAM_WORDS, 0.75).tags(seen) == {WIND}
    assert TagDesign(NGRAM, 0.5).tags(seen) == {LIGHT}


def test_no_plain_design_hands_a_title_over():
    seen = signals({"빛": 0.25}, llm=[WAVE])
    for kind in (NGRAM, VECTOR, MEAN, NGRAM_WORDS):
        assert not TagDesign(kind, 0.5).hands_over(seen)


def test_an_unsure_title_is_handed_over_and_gets_exactly_the_llm_answer():
    design = TagDesign(NGRAM_LLM, 0.5, 0.125)
    seen = signals({"빛": 0.75, "바람": 0.25}, words=[WIND], llm=[WAVE])
    assert design.hands_over(seen)
    assert design.tags(seen) == {WAVE}          # 모델이 자신 있던 "빛"도 남지 않는다. 제목째 맡긴다
    assert TagDesign(NGRAM_LLM, 0.5, 0.125).tags(signals({"빛": 0.25}, llm=[])) == frozenset()


def test_a_sure_title_is_decided_by_the_ngram_scores_alone():
    design = TagDesign(NGRAM_LLM, 0.5, 0.125)
    seen = signals({"빛": 0.75, "바람": 0.0625}, {"빛": 0.0, "바람": 1.0}, words=[WIND], llm=[WAVE])
    assert not design.hands_over(seen)
    assert design.tags(seen) == {LIGHT}


def test_the_unsure_band_holds_its_lower_end_and_not_its_upper_end():
    design = TagDesign(NGRAM_LLM, 0.5, 0.125)
    assert design.hands_over(signals({"빛": 0.125}))
    assert not design.hands_over(signals({"빛": 0.5}))
    assert not design.hands_over(signals({"빛": 0.0625}))
    assert design.tags(signals({"빛": 0.5}, llm=[WAVE])) == {LIGHT}


def test_the_vector_scores_never_decide_who_is_handed_over():
    design = TagDesign(NGRAM_LLM, 0.5, 0.125)
    assert not design.hands_over(signals({"빛": 0.0}, {"빛": 0.25}))


@pytest.mark.parametrize("kind", [NGRAM, VECTOR, MEAN, NGRAM_WORDS])
def test_a_plain_design_takes_no_unsure_band(kind):
    with pytest.raises(ValueError, match="애매한 구간이 없습니다"):
        TagDesign(kind, 0.5, 0.125)


@pytest.mark.parametrize("unsure_from", [None, 0.5, 0.75])
def test_the_unsure_band_must_start_below_the_threshold(unsure_from):
    with pytest.raises(ValueError, match="낮은 점수에서 시작"):
        TagDesign(NGRAM_LLM, 0.5, unsure_from)


def test_an_unknown_design_is_refused():
    with pytest.raises(ValueError, match="모르는 설계"):
        TagDesign("guess", 0.5)
    assert len(set(DESIGN_KINDS)) == len(DESIGN_KINDS) == 5
