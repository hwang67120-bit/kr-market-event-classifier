"""제목을 글자 조각의 무게로 바꾸는 것. 제목은 모두 시험용으로 지어낸 것이다."""
import math

import pytest

from kmec.train.title_ngrams import NgramWeights, fit_ngrams, ngrams_of


def test_a_title_is_cut_into_pieces_of_one_two_and_three_letters():
    assert ngrams_of("가나다") == {"가": 1, "나": 1, "다": 1, "가나": 1, "나다": 1, "가나다": 1}


def test_a_repeated_piece_is_counted_each_time():
    assert ngrams_of("가가가")["가"] == 3
    assert ngrams_of("가가가")["가가"] == 2


def test_capital_letters_and_extra_blanks_make_no_difference():
    assert ngrams_of("  AI   칩 ") == ngrams_of("ai 칩")


def test_a_title_shorter_than_a_piece_has_no_such_piece():
    assert ngrams_of("가") == {"가": 1}
    assert ngrams_of("") == {}


def test_only_pieces_seen_in_enough_titles_are_kept():
    weights = fit_ngrams(["가나", "가다", "라마"], min_titles=2)
    assert weights.ngrams == ("가",)


def test_kept_pieces_are_sorted_so_the_same_titles_give_the_same_positions():
    assert fit_ngrams(["나가", "가나"], min_titles=2).ngrams == ("가", "나")
    assert fit_ngrams(["가나", "나가"], min_titles=2).ngrams == ("가", "나")


def test_a_piece_in_every_title_has_rarity_one_and_a_rarer_piece_has_more():
    weights = fit_ngrams(["가나", "가나", "가다", "가다"], min_titles=2)
    rarity = dict(zip(weights.ngrams, weights.rarity))
    assert rarity["가"] == pytest.approx(1.0)
    assert rarity["나"] == pytest.approx(math.log(5 / 3) + 1)


def test_no_piece_kept_is_an_error():
    with pytest.raises(ValueError, match="글자 조각이 없습니다"):
        fit_ngrams(["가", "나"], min_titles=2)


def test_the_weights_of_one_title_have_length_one():
    weights = fit_ngrams(["가나다 수주", "가나다 계약", "라마 수주"], min_titles=2)
    row = weights.row("가나다 수주 수주")
    assert math.sqrt(sum(value * value for value in row.values())) == pytest.approx(1.0)


def test_a_piece_counted_twice_weighs_twice():
    weights = NgramWeights(["가", "나"], [1.0, 1.0])
    row = weights.row("가가나")
    assert row[0] == pytest.approx(2 * row[1])


def test_a_rarer_piece_weighs_more():
    weights = NgramWeights(["가", "나"], [1.0, 3.0])
    row = weights.row("가나")
    assert row[1] == pytest.approx(3 * row[0])


def test_pieces_not_kept_are_ignored_and_a_title_with_none_is_empty():
    weights = NgramWeights(["가"], [1.0])
    assert weights.row("가하") == {0: pytest.approx(1.0)}
    assert weights.row("하하") == {}


def test_pieces_and_rarity_must_match():
    with pytest.raises(ValueError, match="수가 같고"):
        NgramWeights(["가", "나"], [1.0])
    with pytest.raises(ValueError, match="하나 이상"):
        NgramWeights([], [])
