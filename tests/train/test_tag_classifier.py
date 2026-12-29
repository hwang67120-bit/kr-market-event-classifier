"""작은 분류 모델의 학습. 제목은 모두 시험용으로 지어낸 것이다.

torch 가 있어야 도는 시험이다. 평소의 실행 환경(.venv)에는 torch 가 없어 건너뛰고, 학습용 실행 환경(.venv-train)의
파이썬으로 돌린다 (README의 "작은 분류 모델"). 그래픽카드는 쓰지 않는다.
"""
import importlib.util
from datetime import date

import pytest

from kmec.domain.tag_classifying import LabeledTitle
from kmec.train import tag_classifier
from kmec.train.tag_classifier import (
    MODEL_FILE,
    CachedVectors,
    ClassifierLibrariesMissing,
    ClassifierNotSaved,
    HeadPlan,
    TagClassifierTrainer,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch가 없는 실행 환경 (학습용 실행 환경에서 돌린다)")
UPPERS = ("빛", "바람")
DAY = date(2026, 1, 5)
NGRAM = HeadPlan("ngram", hidden=0, l2=0.0, learning_rate=0.1, steps=200, seed=0)
VECTOR = HeadPlan("vector", hidden=0, l2=0.0, learning_rate=0.1, steps=200, seed=0)


def labeled(number: int, title: str, wanted=(), either=()) -> LabeledTitle:
    return LabeledTitle(f"doc-{number}", title, DAY, frozenset(wanted), frozenset(either))


TITLES = [
    labeled(1, "가나 지붕판 공장 착공", ["빛"]),
    labeled(2, "다라 지붕판 수출 계약", ["빛"]),
    labeled(3, "마바 날개 공장 증설", ["바람"]),
    labeled(4, "사아 날개 수출 계약", ["바람"]),
    labeled(5, "자차 과자 공장 착공"),
    labeled(6, "카타 과자 수출 계약"),
]


def test_a_plan_names_a_known_kind_of_features():
    with pytest.raises(ValueError, match="features"):
        HeadPlan("words", hidden=0, l2=0.0, learning_rate=0.1, steps=1, seed=0)


def test_vectors_are_computed_once_per_title():
    asked = []
    cached = CachedVectors(lambda title: asked.append(title) or [float(len(title))])
    assert [cached("가나"), cached("가나"), cached("다")] == [[2.0], [2.0], [1.0]]
    assert asked == ["가나", "다"]


@pytest.mark.skipif(HAS_TORCH, reason="학습용 라이브러리가 있는 실행 환경")
def test_training_without_torch_says_which_environment_to_use():
    with pytest.raises(ClassifierLibrariesMissing, match="학습용 실행 환경"):
        TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES)


@needs_torch
def test_it_learns_which_letters_go_with_which_tag():
    model = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES)
    light, wind, neither = model.scores(["하하 지붕판 계약", "하하 날개 착공", "하하 과자 증설"])
    assert light["빛"] > 0.8 and light["바람"] < 0.2
    assert wind["바람"] > 0.8 and wind["빛"] < 0.2
    assert neither["빛"] < 0.2 and neither["바람"] < 0.2


@needs_torch
def test_scores_are_one_row_per_title_with_every_tag_between_zero_and_one():
    model = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES)
    rows = model.scores(["가나 지붕판", "아무 글자"])
    assert [sorted(row) for row in rows] == [sorted(UPPERS)] * 2
    assert all(0.0 <= score <= 1.0 for row in rows for score in row.values())
    assert model.scores([]) == []


@needs_torch
def test_a_tag_marked_either_is_not_learned_as_absent():
    """붙어도 되고 안 붙어도 되는 태그는 '없다'로 배우지 않는다.

    날개를 말하는 제목 넷에 바람을 '붙어도 됨'으로 두면 다른 제목에서 배운 대로 바람 점수가 높게 남고,
    '없음'으로 두면 그 제목들의 바람 점수가 낮아지게 배운다.
    """
    title = "파하 날개 납품"
    as_either = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES + [labeled(7, title, either=["바람"])] * 4)
    as_absent = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES + [labeled(7, title)] * 4)
    assert as_either.scores([title])[0]["바람"] > 0.5
    assert as_absent.scores([title])[0]["바람"] < 0.1


@needs_torch
def test_the_same_seed_gives_the_same_model():
    first = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES).scores(["가나 지붕판"])
    second = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES).scores(["가나 지붕판"])
    assert first == second


@needs_torch
def test_more_pressing_keeps_scores_closer_to_the_middle():
    """누르는 세기(l2)가 크면 무게가 작아져, 학습한 제목에도 덜 확신한다."""
    free = TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES).scores(["가나 지붕판 공장 착공"])[0]["빛"]
    pressed_plan = HeadPlan("ngram", hidden=0, l2=0.1, learning_rate=0.1, steps=200, seed=0)
    pressed = TagClassifierTrainer(UPPERS).fit(pressed_plan, TITLES).scores(["가나 지붕판 공장 착공"])[0]["빛"]
    assert pressed < free - 0.1


@needs_torch
def test_a_hidden_layer_also_learns():
    plan = HeadPlan("ngram", hidden=8, l2=0.0, learning_rate=0.05, steps=300, seed=0)
    light = TagClassifierTrainer(UPPERS).fit(plan, TITLES).scores(["하하 지붕판 계약"])[0]
    assert light["빛"] > 0.8 and light["바람"] < 0.2


@needs_torch
def test_a_hidden_layer_learns_what_a_linear_model_cannot():
    """두 글자 가운데 하나만 있을 때 붙는 태그. 직선 하나로는 가를 수 없고, 숨은 층이 있어야 배운다."""
    def two_letters(title: str) -> list[float]:
        return [float("가" in title), float("나" in title)]

    only_one = [labeled(1, "가", ["빛"]), labeled(2, "나", ["빛"]), labeled(3, "가나"), labeled(4, "다")]
    plan = HeadPlan("vector", hidden=16, l2=0.0, learning_rate=0.05, steps=500, seed=0)
    first, second, both, neither = TagClassifierTrainer(UPPERS, two_letters).fit(plan, only_one).scores(
        ["가", "나", "가나", "다"])
    assert first["빛"] > 0.8 and second["빛"] > 0.8
    assert both["빛"] < 0.2 and neither["빛"] < 0.2


def fake_vector(title: str) -> list[float]:
    """낱말이 있으면 그 자리에 값을 주는 가짜 문장 벡터. 첫 자리는 값이 크고 둘째 자리는 아주 작다. 셋째 자리는 늘 같다."""
    return [1000.0 * ("지붕판" in title), 0.001 * ("날개" in title), 7.0]


@needs_torch
def test_vector_features_are_scaled_so_a_small_valued_place_counts_as_much_as_a_large_one():
    model = TagClassifierTrainer(UPPERS, fake_vector).fit(VECTOR, TITLES)
    light, wind, neither = model.scores(["하하 지붕판", "하하 날개", "하하"])
    assert light["빛"] > 0.8 and light["바람"] < 0.2
    assert wind["바람"] > 0.8 and wind["빛"] < 0.2      # 값이 0.001뿐인 자리로도 가른다
    assert neither["빛"] < 0.2 and neither["바람"] < 0.2


@needs_torch
def test_vector_features_need_something_that_makes_vectors():
    with pytest.raises(ValueError, match="문장 벡터"):
        TagClassifierTrainer(UPPERS).fit(VECTOR, TITLES)


@needs_torch
@pytest.mark.parametrize("plan, vector_of", [
    (NGRAM, None), (VECTOR, fake_vector),
    (HeadPlan("ngram", hidden=8, l2=0.0, learning_rate=0.05, steps=50, seed=0), None)])
def test_a_saved_model_scores_the_same_after_it_is_opened_again(tmp_path, plan, vector_of):
    trainer = TagClassifierTrainer(UPPERS, vector_of)
    model = trainer.fit(plan, TITLES)
    model.save(tmp_path / "model")
    opened = trainer.load(tmp_path / "model")
    asked = ["하하 지붕판 계약", "하하 날개 착공", "처음 보는 글"]
    assert opened.plan == plan
    for again, before in zip(opened.scores(asked), model.scores(asked), strict=True):
        assert again == pytest.approx(before)


@needs_torch
def test_opening_a_folder_without_a_model_says_so(tmp_path):
    with pytest.raises(ClassifierNotSaved, match=MODEL_FILE):
        TagClassifierTrainer(UPPERS).load(tmp_path / "nothing")


@needs_torch
def test_a_model_trained_for_other_tags_is_not_opened(tmp_path):
    TagClassifierTrainer(UPPERS).fit(NGRAM, TITLES).save(tmp_path / "model")
    with pytest.raises(ClassifierNotSaved, match="상위 태그가 바뀌었습니다"):
        TagClassifierTrainer(("빛", "물")).load(tmp_path / "model")


# ── 0이 아닌 칸만 계산하기 ─────────────────────────────────────────────────────

@needs_torch
@pytest.mark.parametrize("hidden", [0, 8])
def test_skipping_the_empty_places_changes_no_score(monkeypatch, hidden):
    """글자 조각의 표는 거의 다 0이라 0이 아닌 칸만으로 학습한다. 모든 칸으로 학습한 것과 점수가 같아야 한다."""
    plan = HeadPlan("ngram", hidden=hidden, l2=1e-4, learning_rate=0.05, steps=200, seed=0)
    asked = [item.title for item in TITLES] + ["하하 지붕판 계약", "하하 과자 증설"]
    quick = TagClassifierTrainer(UPPERS).fit(plan, TITLES).scores(asked)
    monkeypatch.setattr(tag_classifier._NgramFeatures, "mostly_zeros", False)
    plain = TagClassifierTrainer(UPPERS).fit(plan, TITLES).scores(asked)
    assert [row[name] for row in quick for name in UPPERS] == pytest.approx(
        [row[name] for row in plain for name in UPPERS], abs=1e-4)


@needs_torch
def test_the_table_of_letter_pieces_is_learned_from_its_filled_places_only(monkeypatch):
    seen = []
    real = tag_classifier._head_output

    def watched(head, rows):
        seen.append(rows.is_sparse)
        return real(head, rows)

    monkeypatch.setattr(tag_classifier, "_head_output", watched)
    TagClassifierTrainer(UPPERS).fit(HeadPlan("ngram", hidden=0, l2=0.0, learning_rate=0.1, steps=2, seed=0), TITLES)
    TagClassifierTrainer(UPPERS, fake_vector).fit(
        HeadPlan("vector", hidden=0, l2=0.0, learning_rate=0.1, steps=2, seed=0), TITLES)
    assert seen == [True, True, False, False]       # 글자 조각은 채워진 칸만, 문장 벡터는 모든 칸
