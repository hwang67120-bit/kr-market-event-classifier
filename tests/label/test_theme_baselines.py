import pytest

from kmec.domain.themes import ThemeBucket
from kmec.label.theme_baselines import (
    best_threshold,
    bucket_text,
    count_right,
    has_theme_word,
    lead_over_siblings,
    similarity,
)

EAST, NORTH, WEST = [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]
NORTH_EAST = [1.0, 1.0]


def test_a_bucket_becomes_its_name_and_description():
    assert bucket_text(ThemeBucket("햇빛", "햇빛으로 전기를 만드는 일")) == "햇빛: 햇빛으로 전기를 만드는 일"


# ── 벡터 유사성 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("first, second, expected", [
    (EAST, EAST, 1.0),              # 같은 방향
    (EAST, NORTH, 0.0),             # 직각
    (EAST, WEST, -1.0),             # 반대 방향
    (EAST, NORTH_EAST, 0.7071),     # 45도
    (EAST, [5.0, 0.0], 1.0),        # 길이는 상관없고 방향만 본다
])
def test_similarity_is_about_direction_only(first, second, expected):
    assert similarity(first, second) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("first, second", [(EAST, [1.0, 0.0, 0.0]), (EAST, [0.0, 0.0])])
def test_similarity_refuses_vectors_it_cannot_compare(first, second):
    with pytest.raises(ValueError):
        similarity(first, second)


def test_the_lead_is_positive_only_when_the_target_is_the_closest():
    assert lead_over_siblings(EAST, EAST, [NORTH, NORTH_EAST]) == pytest.approx(1 - 0.7071, abs=1e-4)
    assert lead_over_siblings(NORTH_EAST, NORTH, [NORTH_EAST, WEST]) == pytest.approx(0.7071 - 1, abs=1e-4)
    assert lead_over_siblings(NORTH_EAST, NORTH, [EAST]) == pytest.approx(0.0, abs=1e-9)   # 비기면 앞서지 않는다


# ── 낱말 규칙 ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("title, expected", [
    ("가나다, 햇빛 발전소 준공", True),
    ("볕 좋은 날 전기 넉넉", True),
    ("라마바, 바람 발전기 수출", False),
    ("", False),
])
def test_the_word_rule_looks_for_any_theme_word(title, expected):
    assert has_theme_word(title, ("햇빛", "볕")) is expected


# ── 기준값 ────────────────────────────────────────────────────────────────────

def test_right_means_real_above_and_fake_at_or_below_the_threshold():
    real, fake = [0.9, 0.5, 0.2], [0.5, 0.1]
    assert count_right(real, fake, 0.5) == 1 + 2      # 기준값과 같은 점수는 남기지 않는다
    assert count_right(real, fake, 0.15) == 3 + 1
    assert count_right(real, fake, 0.95) == 0 + 2


def test_the_best_threshold_sits_between_two_scores_and_gets_the_most_right():
    real, fake = [0.9, 0.8], [0.6, 0.2, 0.1]
    threshold = best_threshold(real, fake)
    assert threshold == pytest.approx(0.7)             # 0.6과 0.8 사이. 여기서 5개가 맞는다
    assert count_right(real, fake, threshold) == 5


def test_the_lowest_of_equally_good_thresholds_is_chosen():
    real, fake = [0.9, 0.5], [0.7, 0.1]
    assert count_right(real, fake, 0.3) == count_right(real, fake, 0.8) == 3   # 둘이 똑같이 좋다
    assert best_threshold(real, fake) == pytest.approx(0.3)


def test_a_threshold_needs_two_different_scores():
    with pytest.raises(ValueError, match="둘 이상"):
        best_threshold([0.5], [0.5])
