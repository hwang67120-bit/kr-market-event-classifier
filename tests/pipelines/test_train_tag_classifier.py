"""작은 분류 모델을 학습하고 재는 명령. 학습기는 가짜를 쓴다. 회사와 제목은 모두 시험용으로 지어낸 것이다.

진짜로 학습하는 부분(kmec.train.tag_classifier)은 tests/train/test_tag_classifier.py 가 본다.
"""
import importlib.util
import json
import shutil
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.tag_classifying import LabeledTitle, in_fixed_order, title_key
from kmec.domain.tags import Tag, load_tags
from kmec.evaluate.tag_scores import Counts
from kmec.pipelines import train_tag_classifier as command
from kmec.pipelines.tag_measuring import MEASURING_ANSWERS, TRAINING_ANSWERS, load_titled_answers
from kmec.pipelines.train_tag_classifier import (
    CANDIDATES,
    CHOICE_FILE,
    CURVE_SHARES,
    DONE,
    NOT_DONE,
    THRESHOLDS,
    WARM_UP_TITLE,
    Tried,
    best_tried,
    classifier_folder,
    counts_at,
    held_out_scores,
    labeled_titles,
    run_measurement,
    run_training,
    try_candidates,
)
from kmec.store.db import add_document, connect
from kmec.store.news_tags import StoredTags, add_news_tags
from kmec.train.tag_classifier import FEATURE_KINDS, HeadPlan, TagClassifierTrainer
from tag_fixtures import tag_answers_text

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 29, 3, 0, tzinfo=timezone.utc)      # 한국 날짜로 2026-12-29
MONDAY, TUESDAY, WEDNESDAY, NEXT_WEEK = date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 12)


def news(number: int, title: str, day: date) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001", "가나다",
                    title, day)


# 학습에 쓰는 정답(1벌과 2벌): 문서, 꼭 붙어야 하는 태그, 붙어도 되는 태그. 사흘치다
TRAINING = [
    (news(1, "가나다전자, 반도체 공장 착공", MONDAY), ["반도체"], []),
    (news(2, "가나다, 새 과자 출시", MONDAY), [], []),
    (news(3, "라마, 조선 부문 4척 수주", MONDAY), ["조선"], []),
    (news(4, "바사, 금융 상품 출시", TUESDAY), ["금융"], []),
    (news(5, "가나다 임원 인사", TUESDAY), [], []),
    (news(6, "아자, 방산 계약을 조선 부문이 맡아", TUESDAY), ["방산"], ["조선"]),
    (news(7, "차카, 바이오 임상 시작", WEDNESDAY), ["바이오/신약"], []),
    (news(8, "오늘의 증시 마감", WEDNESDAY), [], []),
]
FIRST_ANSWERS = 5      # 그 가운데 1벌에 넣는 수. 나머지는 2벌에 넣는다
# 재는 데만 쓰는 정답(3벌). 넷째 제목에는 태그 이름이 없어 가짜 모델이 놓친다
MEASURING = [
    (news(11, "타파, 반도체 증산", NEXT_WEEK), ["반도체"], []),
    (news(12, "하하, 라면 값 인상", NEXT_WEEK), [], []),
    (news(13, "거너, 조선 부문 LNG선 수주", NEXT_WEEK), ["조선"], ["에너지"]),
    (news(14, "더러, 발사 시험 성공", NEXT_WEEK), ["우주항공"], []),
]
# 재는 데만 쓰는 정답 하나 더(4벌)
MEASURING_4 = [
    (news(21, "버서, 금융 지주 실적", NEXT_WEEK), ["금융"], []),
    (news(22, "어저, 방산 수출 계약", NEXT_WEEK), ["방산"], []),
]
MEASURING_TITLES = {document.title for document, _, _ in MEASURING + MEASURING_4}
# 자동 라벨만 있는 제목: 문서와, 방식 F가 붙였다고 치는 상위 태그
AUTO_ONLY = [
    (news(31, "커터, 조선 도크 증설", MONDAY), ["조선"]),
    (news(32, "퍼허, 주주 총회 소집", TUESDAY), []),
    (news(33, "타파,  반도체 증산", WEDNESDAY), ["반도체"]),     # 3벌의 제목과 글이 같다(빈칸만 다름). 학습에서 빠져야 한다
    (news(34, "가나다,  새 과자 출시", WEDNESDAY), ["바이오"]),   # 학습 정답 2번과 글이 같다. 자동 라벨은 틀렸다
]
# 학습 정답의 문서에도 자동 라벨이 붙어 있다. 5번 문서의 자동 라벨은 틀렸다(사람은 태그가 없다고 매겼다)
AUTO_ON_ANSWERS = [(document, ["반도체"] if number == 5 else list(required))
                   for number, (document, required, _) in enumerate(TRAINING, start=1)]

# 가짜 학습기에서 후보를 가르는 값은 누르는 세기(l2)다
GOOD = HeadPlan("ngram", hidden=0, l2=1.0, learning_rate=0.1, steps=1, seed=0)
POOR = HeadPlan("ngram", hidden=0, l2=2.0, learning_rate=0.1, steps=1, seed=0)
# 누르는 세기 → (제목에 이름이 든 태그에 주는 점수, 모든 제목의 "금융"에 주는 점수)
#  GOOD: 기준값 0.15~0.4에서 모두 맞고, 0.1 이하에서는 모든 제목에 금융이 붙는다.
#  POOR: 맞는 태그가 붙는 기준값(0.2 이하)에서는 금융도 함께 붙는다.
SCORES_BY_L2 = {1.0: (0.45, 0.12), 2.0: (0.25, 0.22)}
SAVED_PLAN = "fake_model.json"


class FakeModel:
    def __init__(self, trainer: "FakeTrainer", plan: HeadPlan):
        self.trainer, self.plan = trainer, plan

    def scores(self, titles):
        self.trainer.scored.append(list(titles))
        named, finance = SCORES_BY_L2[self.plan.l2]
        return [{name: max(named * (name in title), finance * (name == "금융"))
                 for name in self.trainer.upper_names} for title in titles]

    def save(self, folder) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / SAVED_PLAN).write_text(json.dumps(asdict(self.plan)), encoding="utf-8")


class FakeTrainer:
    """제목에 태그 이름이 들어 있으면 그 태그에 점수를 주는 가짜. 무엇으로 학습했고 무엇을 물었는지 적어 둔다."""

    def __init__(self, upper_names):
        self.upper_names = tuple(upper_names)
        self.fits: list[tuple[HeadPlan, list[LabeledTitle]]] = []
        self.scored: list[list[str]] = []

    def fit(self, plan, titles):
        self.fits.append((plan, list(titles)))
        return FakeModel(self, plan)

    def load(self, folder):
        return FakeModel(self, HeadPlan(**json.loads((folder / SAVED_PLAN).read_text(encoding="utf-8"))))


class Opener:
    """학습기를 여는 함수의 가짜. 무엇으로 열었는지 적어 둔다."""

    def __init__(self):
        self.opened_with: list[tuple] = []
        self.trainer: FakeTrainer | None = None

    def __call__(self, features, tag_set, settings):
        self.opened_with.append((features, tag_set.fingerprint, settings.repo_dir))
        self.trainer = FakeTrainer(tag_set.upper_names)
        return self.trainer


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 태그 정답 세 벌을 시험용으로 바꾸고 그 문서를 DB에 넣는다."""
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs, ignore=shutil.ignore_patterns("local.toml"))
    fingerprint = load_tags(configs / "tags.toml").fingerprint
    for number, answers in ((1, TRAINING[:FIRST_ANSWERS]), (2, TRAINING[FIRST_ANSWERS:]), (3, MEASURING),
                            (4, MEASURING_4)):
        (configs / f"tag_answers_{number}.toml").write_text(tag_answers_text(fingerprint, answers), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.setattr(command, "CANDIDATES", {"ngram": (POOR, GOOD), "vector": (GOOD,)})
    settings = load_settings(configs)
    labeler = command.auto_labeler(settings, load_tags(configs / "tags.toml"))
    conn = connect(settings.db_file)
    for document in [item[0] for item in TRAINING + MEASURING + MEASURING_4 + AUTO_ONLY]:
        add_document(conn, document, raw_key=document.doc_id)
    for document, names in AUTO_ON_ANSWERS + AUTO_ONLY:       # "바이오/신약"은 세부 태그까지 붙은 것으로 넣는다
        stored = StoredTags(frozenset(Tag(*name.split("/")) for name in names), 0)
        add_news_tags(conn, document.doc_id, labeler, stored, NOW)
    add_news_tags(conn, AUTO_ONLY[0][0].doc_id, "다른 방식", StoredTags(frozenset({Tag("금융")}), 0), NOW)
    conn.commit()
    conn.close()
    return tmp_path / "repo"


def settings_of(repo):
    return load_settings(repo / "configs")


def training_of(repo):
    return load_titled_answers(settings_of(repo), TRAINING_ANSWERS)


def record_of(repo, what: str) -> dict:
    path = repo / "results" / "2026-12-29-tag-classifier" / f"ngram-{what}.json"
    return json.loads(path.read_text(encoding="utf-8"))


# ── 학습에 쓰는 자료 ──────────────────────────────────────────────────────────

def test_a_labeled_title_carries_the_day_and_both_kinds_of_tags(repo):
    by_title = {item.title: item for item in labeled_titles(training_of(repo).titled)}
    defence = by_title["아자, 방산 계약을 조선 부문이 맡아"]
    assert (defence.day, defence.wanted, defence.either) == (TUESDAY, {"방산"}, {"조선"})
    assert by_title["차카, 바이오 임상 시작"].wanted == {"바이오"}      # 세부 태그는 상위 태그로 본다
    assert len(by_title) == len(TRAINING)


# ── 떼어 두고 재기 ────────────────────────────────────────────────────────────

def test_each_day_is_scored_by_a_model_that_never_saw_that_day(repo):
    loaded = training_of(repo)
    titles = labeled_titles(loaded.titled)
    trainer = FakeTrainer(loaded.tag_set.upper_names)
    scores = held_out_scores(trainer, GOOD, titles)
    day_of = {item.title: item.day for item in titles}
    assert len(trainer.fits) == 3 and set(scores) == {item.doc_id for item in titles}
    for (_, trained_with), asked in zip(trainer.fits, trainer.scored):
        asked_days = {day_of[title] for title in asked}
        assert len(asked_days) == 1 and not asked_days & {item.day for item in trained_with}
        assert len(trained_with) + len(asked) == len(titles)


def test_scores_come_back_under_the_document_they_belong_to(repo):
    loaded = training_of(repo)
    titles = labeled_titles(loaded.titled)
    scores = held_out_scores(FakeTrainer(loaded.tag_set.upper_names), GOOD, titles)
    for item in titles:
        assert scores[item.doc_id]["반도체"] == (0.45 if "반도체" in item.title else 0.0)


def test_a_smaller_share_trains_on_the_first_part_of_the_fixed_order(repo):
    loaded = training_of(repo)
    titles = labeled_titles(loaded.titled)
    trainer = FakeTrainer(loaded.tag_set.upper_names)
    held_out_scores(trainer, GOOD, titles, training_share=0.5)
    for (_, trained_with), asked in zip(trainer.fits, trainer.scored):
        others = in_fixed_order([item for item in titles if item.title not in asked])
        assert trained_with == others[:round(len(others) * 0.5)]
        assert 0 < len(trained_with) < len(others)


def test_counts_at_a_threshold(repo):
    loaded = training_of(repo)
    scores = held_out_scores(FakeTrainer(loaded.tag_set.upper_names), GOOD, labeled_titles(loaded.titled))
    assert counts_at(loaded.titled, scores, 0.4) == Counts(hit=5, missed=0, wrong=0)
    assert counts_at(loaded.titled, scores, 0.5) == Counts(hit=0, missed=5, wrong=0)
    # 0.1에서는 모든 제목에 금융이 붙는다: 금융이 정답인 제목 하나만 빼고 일곱 개가 틀림
    assert counts_at(loaded.titled, scores, 0.1) == Counts(hit=5, missed=0, wrong=7)


def test_a_tag_that_may_be_attached_is_not_counted_wrong(repo):
    loaded = training_of(repo)
    defence = next(item for item in loaded.titled if "방산" in item.document.title)
    scores = {defence.answer.doc_id: {"방산": 0.9, "조선": 0.9}}
    assert counts_at([defence], scores, 0.5) == Counts(hit=1, missed=0, wrong=0)


# ── 고르기 ────────────────────────────────────────────────────────────────────

def test_every_candidate_is_tried_at_every_threshold(repo):
    loaded = training_of(repo)
    tried = try_candidates(FakeTrainer(loaded.tag_set.upper_names), [POOR, GOOD], loaded.titled)
    assert [(one.plan, one.threshold) for one in tried] == [(plan, threshold) for plan in (POOR, GOOD)
                                                            for threshold in THRESHOLDS]


def test_the_best_is_the_highest_f1_and_the_earlier_one_on_a_tie():
    low, high = Counts(hit=1, missed=1, wrong=1), Counts(hit=2, missed=0, wrong=0)
    nothing = Counts(hit=0, missed=2, wrong=0)                    # 붙인 것이 없어 F1을 낼 수 없다
    assert best_tried([Tried(POOR, 0.1, low), Tried(GOOD, 0.2, high), Tried(GOOD, 0.3, high)]).threshold == 0.2
    assert best_tried([Tried(POOR, 0.1, nothing), Tried(GOOD, 0.2, low)]).plan == GOOD
    assert best_tried([Tried(POOR, 0.1, nothing), Tried(GOOD, 0.2, nothing)]).plan == POOR


# ── 학습 ──────────────────────────────────────────────────────────────────────

def test_training_picks_the_candidate_and_threshold_that_did_best_on_held_out_days(repo, capsys):
    opener = Opener()
    assert run_training(settings_of(repo), "ngram", opener, now=lambda: NOW) == DONE
    chosen = json.loads((classifier_folder(settings_of(repo), "ngram") / CHOICE_FILE).read_text(encoding="utf-8"))
    assert chosen == {"plan": asdict(GOOD), "threshold": 0.15}
    out = capsys.readouterr().out
    assert "제목 8개 (태그가 있는 것 5개), 방식 ngram, 날짜 3일" in out
    assert "고른 것: 숨은 층 0, 누르는 세기 1, 고치는 횟수 1, 기준값 0.15" in out
    assert "나머지 날들의 제목 가운데 100%로 학습했을 때: 정밀도 1.00, 재현율 1.00" in out


def test_the_kept_model_is_the_chosen_candidate_trained_on_every_training_title(repo):
    opener = Opener()
    run_training(settings_of(repo), "ngram", opener, now=lambda: NOW)
    plan, trained_with = opener.trainer.fits[-1]
    folder = classifier_folder(settings_of(repo), "ngram")
    assert plan == GOOD and len(trained_with) == len(TRAINING)
    assert json.loads((folder / SAVED_PLAN).read_text(encoding="utf-8")) == asdict(GOOD)
    assert folder == repo / "artifacts" / "tag_classifier" / "ngram"
    assert opener.opened_with == [("ngram", load_tags(settings_of(repo).tags_file).fingerprint, repo)]


def test_training_never_touches_the_measuring_titles(repo):
    opener = Opener()
    run_training(settings_of(repo), "ngram", opener, now=lambda: NOW)
    trained = {item.title for _, titles in opener.trainer.fits for item in titles}
    asked = {title for titles in opener.trainer.scored for title in titles}
    assert not (trained | asked) & MEASURING_TITLES


def test_the_training_record_says_what_was_tried_and_holds_no_title(repo):
    times = iter([10.0, 14.5])
    run_training(settings_of(repo), "ngram", Opener(), now=lambda: NOW, timer=lambda: next(times))
    record = record_of(repo, "train")
    conditions = record["conditions"]
    assert conditions["answers_files"] == ["tag_answers_1.toml", "tag_answers_2.toml"]
    assert (conditions["titles"], conditions["features"], conditions["vector_model"]) == (8, "ngram", None)
    assert conditions["days"] == ["2026-01-05", "2026-01-06", "2026-01-07"]
    assert conditions["thresholds"] == list(THRESHOLDS)
    assert conditions["lines"] == {"recall": 0.90, "precision": 0.80}
    assert len(record["tried"]) == 2 * len(THRESHOLDS)
    assert record["chosen"]["plan"] == asdict(GOOD) and record["chosen"]["threshold"] == 0.15
    assert record["chosen"]["upper"]["hit"] == 5
    assert [point["training_share"] for point in record["learning_curve"]] == list(CURVE_SHARES)
    # 일부만 학습했을 때도 고른 후보와 고른 기준값으로 잰다: 가짜 모델은 그때 모두 맞힌다
    assert [(point["upper"]["hit"], point["upper"]["wrong"]) for point in record["learning_curve"]] == [(5, 0)] * 2
    assert (record["titles_tagged"], record["seconds"]) == (5, 4.5)
    text = json.dumps(record, ensure_ascii=False)
    assert not any(document.title in text for document, _, _ in TRAINING)


def test_no_save_keeps_the_model_but_writes_no_result(repo):
    assert run_training(settings_of(repo), "ngram", Opener(), save=False, now=lambda: NOW) == DONE
    assert (classifier_folder(settings_of(repo), "ngram") / CHOICE_FILE).is_file()
    assert not (repo / "results").exists()


def test_the_vector_record_names_the_model_the_vectors_come_from(repo):
    run_training(settings_of(repo), "vector", Opener(), now=lambda: NOW)
    path = repo / "results" / "2026-12-29-tag-classifier" / "vector-train.json"
    vector_model = json.loads(path.read_text(encoding="utf-8"))["conditions"]["vector_model"]
    assert vector_model["name"] == "Qwen/Qwen2.5-1.5B-Instruct" and len(vector_model["revision"]) == 40


# ── 재는 정답으로 재기 ───────────────────────────────────────────────────────────

def trained(repo) -> None:
    run_training(settings_of(repo), "ngram", Opener(), save=False, now=lambda: NOW)


def test_measuring_uses_the_kept_model_and_the_chosen_threshold(repo, capsys):
    trained(repo)
    capsys.readouterr()
    opener = Opener()
    assert run_measurement(settings_of(repo), "ngram", opener, now=lambda: NOW) == DONE
    out = capsys.readouterr().out
    assert "tag_answers_3.toml: 제목 4개, 모델 ngram, 기준값 0.15" in out
    assert "상위 태그 정밀도 1.00, 재현율 0.67, F1 0.80 (맞음 2, 놓침 1, 틀림 0)" in out
    assert "찾아야 할 제목 3개 중 놓친 제목 1개, 잘못 끌어온 제목 0개 (전체 4개)" in out
    assert "넘지 못함" in out
    assert opener.trainer.fits == []                                   # 다시 학습하지 않는다
    assert opener.trainer.scored[0] == [WARM_UP_TITLE]
    assert set(opener.trainer.scored[1]) == {document.title for document, _, _ in MEASURING}


def test_a_lower_chosen_threshold_changes_what_gets_attached(repo):
    trained(repo)
    choice = classifier_folder(settings_of(repo), "ngram") / CHOICE_FILE
    choice.write_text(json.dumps({"plan": asdict(GOOD), "threshold": 0.1}), encoding="utf-8")
    run_measurement(settings_of(repo), "ngram", Opener(), now=lambda: NOW)
    assert record_of(repo, "measure-3")["upper"] == {"hit": 2, "missed": 1, "wrong": 4,
                                                   "precision": pytest.approx(2 / 6, abs=1e-4),
                                                   "recall": pytest.approx(2 / 3, abs=1e-4),
                                                   "f1": pytest.approx(4 / 9, abs=1e-4)}


def test_the_measuring_record_lists_tags_by_document_and_holds_no_title(repo):
    trained(repo)
    times = iter([1.0, 1.5])
    run_measurement(settings_of(repo), "ngram", Opener(), now=lambda: NOW, timer=lambda: next(times))
    record = record_of(repo, "measure-3")
    chip, snack, ship, rocket = (document.doc_id for document, _, _ in MEASURING)
    assert record["tags"] == {chip: ["반도체"], snack: [], ship: ["조선"], rocket: []}
    assert (record["threshold"], record["passes_line"], record["seconds"]) == (0.15, False, 0.5)
    assert (record["titles"], record["titles_to_find"], record["titles_missed"], record["titles_wrong"]) == (4, 3, 1, 0)
    assert record["conditions"]["answers_files"] == ["tag_answers_3.toml"]
    text = json.dumps(record, ensure_ascii=False)
    assert not any(title in text for title in MEASURING_TITLES) and WARM_UP_TITLE not in text


def test_measuring_passes_the_line_when_everything_is_found(repo):
    settings = settings_of(repo)
    fingerprint = load_tags(settings.tags_file).fingerprint
    settings.tag_answers_file(3).write_text(tag_answers_text(fingerprint, MEASURING[:3]), encoding="utf-8")
    trained(repo)
    run_measurement(settings, "ngram", Opener(), now=lambda: NOW)
    assert record_of(repo, "measure-3")["passes_line"] is True


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_measuring_before_training_says_to_train_first(repo, capsys):
    assert command.main(["measure", "--features", "ngram"]) == NOT_DONE
    assert "먼저 train 을 실행합니다" in capsys.readouterr().out


def test_a_missing_title_stops_training(repo, capsys):
    settings = settings_of(repo)
    not_stored = (news(99, "DB에 넣지 않은 글", MONDAY), [], [])
    settings.tag_answers_file(2).write_text(
        tag_answers_text(load_tags(settings.tags_file).fingerprint, TRAINING[FIRST_ANSWERS:] + [not_stored]),
        encoding="utf-8")
    assert command.main(["train", "--features", "ngram"]) == NOT_DONE
    assert "제목이 이 DB에 없습니다" in capsys.readouterr().out
    assert not (repo / "artifacts").exists()


@pytest.mark.skipif(importlib.util.find_spec("torch") is not None, reason="학습용 라이브러리가 있는 실행 환경")
def test_the_real_trainer_without_torch_says_which_environment_to_use(repo, capsys):
    assert command.main(["train", "--features", "ngram", "--no-save"]) == NOT_DONE
    assert "학습용 실행 환경" in capsys.readouterr().out


def test_the_features_must_be_named(repo):
    for arguments in (["train"], ["train", "--features", "words"], ["measure"]):
        with pytest.raises(SystemExit):
            command.main(arguments)


def test_the_ngram_trainer_opens_without_loading_the_small_model(repo):
    settings = settings_of(repo)
    trainer = command.open_trainer("ngram", load_tags(settings.tags_file), settings)
    assert isinstance(trainer, TagClassifierTrainer)


def test_the_real_candidates_match_their_kind_and_the_thresholds_rise():
    assert tuple(CANDIDATES) == FEATURE_KINDS
    for features, plans in CANDIDATES.items():
        assert plans and all(plan.features == features for plan in plans)
        assert len(set(plans)) == len(plans)
    assert list(THRESHOLDS) == sorted(set(THRESHOLDS)) and 0 < THRESHOLDS[0] and THRESHOLDS[-1] < 1
    assert all(0 < share < 1 for share in CURVE_SHARES)
    assert (TRAINING_ANSWERS, MEASURING_ANSWERS) == ((1, 2), (3,))


# ── 자동 라벨로 학습하기 (docs/design.md 33번) ───────────────────────────────

def judged_of(repo) -> list[LabeledTitle]:
    return labeled_titles(training_of(repo).titled)


def auto_of(repo) -> list[LabeledTitle]:
    settings = settings_of(repo)
    return command.auto_labeled_titles(settings, load_tags(settings.tags_file))


def learned_in(fits) -> list[tuple[HeadPlan, list[str]]]:
    return [(plan, [item.doc_id for item in titles]) for plan, titles in fits]


def fits_on_answers_alone(judged) -> list:
    trainer = FakeTrainer(["반도체"])
    for plan in (POOR, GOOD):
        held_out_scores(trainer, plan, judged)
    for share in command.CURVE_SHARES:
        held_out_scores(trainer, GOOD, judged, training_share=share)
    return trainer.fits


def test_a_model_is_named_after_its_features_and_labels():
    assert (command.model_name("ngram"), command.model_name("ngram", "answers")) == ("ngram", "ngram")
    assert (command.model_name("ngram", "auto"), command.model_name("vector", "both")) == ("ngram-auto", "vector-both")


def test_auto_labels_are_what_method_f_stored_and_nothing_else(repo):
    by_doc = {item.doc_id: item for item in auto_of(repo)}
    assert len(by_doc) == len(AUTO_ON_ANSWERS) + len(AUTO_ONLY)
    dock, meeting = (by_doc[document.doc_id] for document, _ in AUTO_ONLY[:2])
    assert (dock.title, dock.day, dock.wanted) == ("커터, 조선 도크 증설", MONDAY, frozenset({"조선"}))   # 다른 방식의 "금융"은 없다
    assert meeting.wanted == frozenset()                       # 붙여 보았는데 0개였던 제목도 온다
    assert by_doc[TRAINING[6][0].doc_id].wanted == frozenset({"바이오"})      # 세부 태그는 상위 태그로 읽는다
    assert all(item.either == frozenset() for item in by_doc.values())


def test_without_stored_auto_labels_the_command_says_to_tag_first(repo, monkeypatch, capsys):
    monkeypatch.setattr(command, "AUTO_LABEL_METHOD", "D")      # 이 방식으로 붙여 둔 태그는 DB에 없다
    assert command.main(["train", "--features", "ngram", "--labels", "auto"]) == NOT_DONE
    out = capsys.readouterr().out
    assert "할 수 없음" in out and "tag_news" in out and ":tag-d:" in out


def test_answers_alone_are_taught_as_they_are(repo):
    judged = judged_of(repo)
    assert command.taught_titles("answers", judged, auto_of(repo), sorted(MEASURING_TITLES)) == judged


def test_auto_taught_titles_leave_out_the_measuring_titles_and_repeats(repo):
    held_back = [f"  {title.replace(' ', '   ')} " for title in sorted(MEASURING_TITLES)]     # 빈칸이 달라도 같은 제목이다
    taught = command.taught_titles("auto", judged_of(repo), auto_of(repo), held_back)
    keys = [title_key(item.title) for item in taught]
    assert len(keys) == len(set(keys)) == len(TRAINING) + 2          # 학습 정답의 문서 8개, 자동 라벨만 있는 것 2개
    assert title_key("타파, 반도체 증산") not in keys                   # 3벌의 제목
    assert {"커터, 조선 도크 증설", "퍼허, 주주 총회 소집"} <= set(keys)
    by_doc = {item.doc_id: item for item in taught}
    assert by_doc[TRAINING[4][0].doc_id].wanted == frozenset({"반도체"})     # 자동 라벨 그대로다. 틀린 것도 그대로 배운다


def test_with_both_the_answer_wins_where_there_is_one(repo):
    taught = command.taught_titles("both", judged_of(repo), auto_of(repo), sorted(MEASURING_TITLES))
    by_key = {title_key(item.title): item for item in taught}
    assert len(taught) == len(by_key) == len(TRAINING) + 2
    assert by_key["가나다 임원 인사"].wanted == frozenset()                  # 자동 라벨은 "반도체"였다
    assert by_key["가나다, 새 과자 출시"].doc_id == TRAINING[1][0].doc_id    # 글이 같은 다른 문서(자동 라벨 "바이오")가 아니다
    assert by_key["아자, 방산 계약을 조선 부문이 맡아"].either == frozenset({"조선"})
    assert by_key["커터, 조선 도크 증설"].wanted == frozenset({"조선"})


def test_a_held_out_day_learns_nothing_from_that_day_or_from_the_same_titles(repo):
    judged, trainer = judged_of(repo), FakeTrainer(["반도체"])
    taught = command.taught_titles("auto", judged, auto_of(repo), sorted(MEASURING_TITLES))
    scores = held_out_scores(trainer, GOOD, judged, taught)
    assert set(scores) == {item.doc_id for item in judged}
    assert len(trainer.fits) == 3                                            # 사흘치를 하루씩 떼어 둔다
    for (_, learned), held_out_day in zip(trainer.fits, (MONDAY, TUESDAY, WEDNESDAY)):
        assert learned and all(item.day != held_out_day for item in learned)
    learned_without_monday = {title_key(item.title) for item in trainer.fits[0][1]}
    assert "가나다, 새 과자 출시" not in learned_without_monday               # 수요일의 문서지만 월요일에 떼어 둔 제목과 글이 같다
    assert "퍼허, 주주 총회 소집" in learned_without_monday


def test_training_on_auto_labels_keeps_its_own_model_and_record(repo, capsys):
    opener, settings = Opener(), settings_of(repo)
    assert run_training(settings, "ngram", opener, labels="auto", now=lambda: NOW) == DONE
    assert "학습에 쓰는 라벨 auto: 제목 10개 (태그가 있는 것 8개)" in capsys.readouterr().out
    assert (classifier_folder(settings, "ngram-auto") / CHOICE_FILE).is_file()
    assert not classifier_folder(settings, "ngram").exists()
    record = record_of(repo, "auto-train")
    assert record["conditions"]["labels"] == "auto"
    assert record["conditions"]["auto_labeler"] == command.auto_labeler(settings, load_tags(settings.tags_file))
    assert (record["taught_titles"], record["taught_titles_tagged"], record["titles_tagged"]) == (10, 8, 5)
    kept_plan, kept_titles = opener.trainer.fits[-1]
    assert len(kept_titles) == 10 and kept_plan == GOOD
    # 고를 때도, 일부만 학습해 볼 때도 자동 라벨의 제목으로 학습한다
    judged, expected = judged_of(repo), FakeTrainer(["반도체"])
    taught = command.taught_titles("auto", judged, auto_of(repo), sorted(MEASURING_TITLES))
    for plan in (POOR, GOOD):
        held_out_scores(expected, plan, judged, taught)
    for share in command.CURVE_SHARES:
        held_out_scores(expected, GOOD, judged, taught, training_share=share)
    assert learned_in(opener.trainer.fits[:-1]) == learned_in(expected.fits)
    assert learned_in(expected.fits) != learned_in(fits_on_answers_alone(judged))
    for _, learned in opener.trainer.fits:
        assert not {title_key(item.title) for item in learned} & {title_key(title) for title in MEASURING_TITLES}


def test_the_record_of_answers_alone_names_no_auto_labeler(repo):
    run_training(settings_of(repo), "ngram", Opener(), now=lambda: NOW)
    record = record_of(repo, "train")
    assert (record["conditions"]["labels"], record["conditions"]["auto_labeler"]) == ("answers", None)
    assert record["taught_titles"] == len(TRAINING)


def test_another_answer_set_can_be_measured(repo):
    trained(repo)
    assert run_measurement(settings_of(repo), "ngram", Opener(), answers_number=4, now=lambda: NOW) == DONE
    record = record_of(repo, "measure-4")
    assert (record["conditions"]["answers_files"], record["titles"]) == (["tag_answers_4.toml"], 2)
    assert record["upper"]["hit"] == 2


def test_the_command_hands_over_the_labels_and_the_answer_set(repo, capsys):
    assert command.main(["measure", "--features", "ngram", "--labels", "both", "--answers", "4"]) == NOT_DONE
    assert "ngram-both" in capsys.readouterr().out               # 그 이름의 모델을 찾았고, 없어서 멈췄다
    with pytest.raises(SystemExit):
        command.main(["measure", "--features", "ngram", "--answers", "1"])      # 학습 정답으로는 재지 않는다
    with pytest.raises(SystemExit):
        command.main(["train", "--features", "ngram", "--answers", "4"])        # 학습에는 재는 정답을 고르는 것이 없다
