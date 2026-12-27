"""태그 미세 조정 명령. 모델은 가짜를 쓴다. 회사와 제목은 모두 시험용으로 지어낸 것이다.

진짜 모델을 올려 학습하는 부분(kmec.train.tag_tuner)은 그래픽카드와 학습용 라이브러리가 있어야 해서 여기서 돌리지 않는다.
"""
import importlib.util
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.tag_tuning import TuningExample, split_examples
from kmec.domain.tags import load_tags
from kmec.evaluate.tag_scores import Counts
from kmec.pipelines import tune_tags
from kmec.pipelines.tune_tags import (
    DONE,
    NOT_DONE,
    PLAN,
    adapter_folder,
    best_epoch,
    model_cache,
    passes_line,
    run_measurement,
    run_training,
)
from kmec.store.db import add_document, connect
from kmec.train.tag_tuner import SmallModelNotFetched, TuningLibrariesMissing, open_small_model

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 27, 3, 0, tzinfo=timezone.utc)      # 한국 날짜로 2026-12-27
MODEL_NAME = "qwen-qwen2.5-1.5b-instruct"                     # 파일 이름에 쓰는 모델 이름
HELD_OUT = 3


def news(number: int, title: str) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001", "가나다",
                    title, date(2026, 1, 2))


FIRST_ANSWERS = 5      # 학습에 쓰는 정답 여덟 개 가운데 1벌에 넣는 수. 나머지는 2벌에 넣는다
# 학습에 쓰는 정답(1벌과 2벌)의 제목과 꼭 붙어야 하는 태그, 붙어도 되는 태그
TRAINING = [
    (news(1, "가나다전자, 새 반도체 공장 착공"), ["반도체"], []),
    (news(2, "가나다, 신제품 과자 출시"), [], []),
    (news(3, "라마조선, 컨테이너선 4척 수주"), ["조선"], []),
    (news(4, "바사은행, 새 예금 상품 출시"), ["금융"], []),
    (news(5, "가나다 임원 인사"), [], []),
    (news(6, "아자중공업, 호위함 건조 계약"), ["방산"], ["조선"]),
    (news(7, "차카제약, 신약 임상 3상 시작"), ["바이오/신약"], []),
    (news(8, "오늘의 증시 마감"), [], []),
]
# 재는 데만 쓰는 정답(3벌)
CHIP, SNACK, SHIP, ROCKET = (news(11, "타파전자, 메모리 반도체 증산"), news(12, "하하식품, 라면 값 인상"),
                             news(13, "거너조선, LNG선 2척 수주"), news(14, "더러항공, 발사체 시험 성공"))
MEASURING = [(CHIP, ["반도체"], []), (SNACK, [], []), (SHIP, ["조선"], ["에너지"]), (ROCKET, ["우주항공"], [])]
RIGHT_ANSWERS = {CHIP.title: "반도체", SHIP.title: "조선", ROCKET.title: "우주항공"}


def answers_text(fingerprint: str, answers: list) -> str:
    text = f'version = 1\ntag_set = "{fingerprint}"\n'
    for document, required, allowed in answers:
        text += (f'\n[[answers]]\ndoc = "{document.doc_id}"\nrequired = {json.dumps(required, ensure_ascii=False)}\n'
                 f'allowed = {json.dumps(allowed, ensure_ascii=False)}\nevents = ["other"]\n')
    return text


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 태그 정답 세 벌을 시험용으로 바꾸고 그 문서를 DB에 넣는다."""
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs, ignore=shutil.ignore_patterns("local.toml"))
    fingerprint = load_tags(configs / "tags.toml").fingerprint
    for number, answers in ((1, TRAINING[:FIRST_ANSWERS]), (2, TRAINING[FIRST_ANSWERS:]), (3, MEASURING)):
        (configs / f"tag_answers_{number}.toml").write_text(answers_text(fingerprint, answers), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    conn = connect(load_settings(configs).db_file)
    for document, _, _ in TRAINING + MEASURING:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()
    return tmp_path / "repo"


def settings_of(repo):
    return load_settings(repo / "configs")


class FakeModel:
    """제목마다 정해 둔 답을 내는 가짜 모델. 학습하면 에폭마다 정해 둔 답으로 바뀐다. 적어 두지 않은 제목에는 "없음"."""

    def __init__(self, answers_by_epoch: dict[int, dict[str, str]]):
        self.answers_by_epoch = answers_by_epoch     # 0은 학습하기 전
        self.epoch = 0
        self.tuned_with: list[TuningExample] = []
        self.asked: list[str] = []

    def answer(self, title: str) -> str:
        self.asked.append(title)
        return self.answers_by_epoch.get(self.epoch, {}).get(title, "없음")

    def tune(self, examples, after_epoch) -> None:
        self.tuned_with = list(examples)
        for epoch in sorted(epoch for epoch in self.answers_by_epoch if epoch > 0):
            self.epoch = epoch
            after_epoch(epoch, 1.0 / epoch, 2.0)

    def save_adapter(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "saved_at_epoch.txt").write_text(str(self.epoch), encoding="utf-8")

    def peak_memory_megabytes(self) -> int:
        return 3069


class Opener:
    """모델을 여는 함수의 가짜. 무엇으로 열었는지 적어 둔다."""

    def __init__(self, model: FakeModel):
        self.model = model
        self.opened_with: list[tuple] = []

    def __call__(self, plan, tag_set, cache, adapter):
        self.opened_with.append((plan, tag_set.fingerprint, cache, adapter))
        return self.model


def training_split() -> tuple[list[TuningExample], list[TuningExample]]:
    examples = [TuningExample(document.doc_id, document.title, frozenset(name.split("/")[0] for name in required))
                for document, required, _ in TRAINING]
    return split_examples(examples, HELD_OUT)


def all_right_at(*epochs: int) -> dict[int, dict[str, str]]:
    """그 에폭들에서는 학습에 쓰는 정답의 제목을 모두 맞히고, 다른 에폭에서는 늘 "없음"이라고 답하게 한다."""
    right = {document.title: ", ".join(name.split("/")[0] for name in required)
             for document, required, _ in TRAINING if required}
    return {epoch: (right if epoch in epochs else {}) for epoch in range(1, 4)}


def train(repo, model: FakeModel, **options):
    opener = Opener(model)
    done = run_training(settings_of(repo), PLAN, opener, **({"held_out_count": HELD_OUT, "now": lambda: NOW} | options))
    return done, opener


def measure(repo, model: FakeModel, epoch, **options):
    opener = Opener(model)
    done = run_measurement(settings_of(repo), PLAN, opener, epoch=epoch, **({"now": lambda: NOW} | options))
    return done, opener


def record_file(repo, what: str) -> Path:
    return repo / "results" / "2026-12-27-tag-tuning" / f"{MODEL_NAME}-round2-{what}.json"


def record(repo, what: str) -> dict:
    return json.loads(record_file(repo, what).read_text(encoding="utf-8"))


# ── 학습 ──────────────────────────────────────────────────────────────────────

def test_the_model_learns_from_every_title_but_the_held_out_ones(repo):
    model = FakeModel(all_right_at(1))
    done, _ = train(repo, model)
    training, held_out = training_split()
    assert done == DONE
    assert sorted(model.tuned_with, key=lambda example: example.doc_id) \
        == sorted(training, key=lambda example: example.doc_id)
    assert len(model.tuned_with) == len(TRAINING) - HELD_OUT
    assert not {example.doc_id for example in model.tuned_with} & {example.doc_id for example in held_out}


def test_an_example_carries_the_title_and_the_upper_tags_that_must_be_given(repo):
    model = FakeModel(all_right_at(1))
    train(repo, model, held_out_count=1)
    expected = {"아자중공업, 호위함 건조 계약": {"방산"},          # 붙어도 되는 태그(조선)는 가르치지 않는다
                "차카제약, 신약 임상 3상 시작": {"바이오"},          # 세부 태그는 상위 태그로 가르친다
                "가나다 임원 인사": frozenset()}
    taught = {example.title: example.uppers for example in model.tuned_with if example.title in expected}
    assert len(taught) >= 2                                          # 하나는 떼어 둔 제목일 수 있다
    assert all(uppers == expected[title] for title, uppers in taught.items())


def test_only_the_held_out_titles_are_asked_after_each_epoch(repo):
    model = FakeModel(all_right_at(1, 2, 3))
    train(repo, model)
    held_out_titles = sorted(example.title for example in training_split()[1])
    assert sorted(model.asked) == sorted(held_out_titles * 3)


def test_the_adapter_of_every_epoch_is_kept_where_the_repository_does_not_upload(repo):
    train(repo, FakeModel(all_right_at(1, 2, 3)))
    folder = repo / "artifacts" / "tag_tuning" / MODEL_NAME / "round-2"       # 첫째 재기의 어댑터와 섞이지 않는다
    assert [(folder / f"epoch-{epoch}" / "saved_at_epoch.txt").read_text(encoding="utf-8") for epoch in (1, 2, 3)] \
        == ["1", "2", "3"]
    assert adapter_folder(settings_of(repo), PLAN, 2) == folder / "epoch-2"


def test_the_model_is_opened_once_without_an_adapter_from_the_place_models_are_kept(repo):
    _, opener = train(repo, FakeModel(all_right_at(1)))
    settings = settings_of(repo)
    assert opener.opened_with == [(PLAN, load_tags(settings.tags_file).fingerprint, model_cache(settings), None)]
    assert model_cache(settings) == repo / "artifacts" / "hf" / "hub"


def test_the_best_epoch_is_the_one_that_scored_highest_on_the_held_out_titles(repo, capsys):
    train(repo, FakeModel(all_right_at(2)))
    assert "떼어 둔 제목의 점수가 가장 좋은 에폭: 2에폭" in capsys.readouterr().out
    assert record(repo, "train")["best_epoch"] == 2


def test_the_best_epoch_is_chosen_by_f1_not_by_precision_alone(repo):
    """1에폭은 하나만 맞히고 틀린 것이 없다(정밀도 1.00). 2에폭은 모두 맞히고 하나를 잘못 붙인다. F1은 2에폭이 높다."""
    examples = training_split()[0] + training_split()[1]
    held_out = split_examples(examples, 7)[1]
    tagged = [example for example in held_out if example.uppers]
    untagged = [example for example in held_out if not example.uppers]
    assert len(tagged) >= 3 and untagged
    right = {example.title: ", ".join(sorted(example.uppers)) for example in tagged}
    model = FakeModel({1: {tagged[0].title: right[tagged[0].title]}, 2: right | {untagged[0].title: "금융"}})
    train(repo, model, held_out_count=7)
    epochs = record(repo, "train")["epochs"]
    assert epochs[0]["held_out"]["upper"]["precision"] > epochs[1]["held_out"]["upper"]["precision"]
    assert record(repo, "train")["best_epoch"] == 2


def test_each_epoch_is_printed_with_its_loss_and_held_out_score(repo, capsys):
    train(repo, FakeModel(all_right_at(2)))
    printed = capsys.readouterr().out
    to_find = sum(len(example.uppers) for example in training_split()[1])
    assert f"1에폭: 손실 1.000, 학습 2초, 떼어 둔 제목 정밀도 없음, 재현율 0.00, F1 없음 (맞음 0, 놓침 {to_find}, 틀림 0)" in printed
    assert f"2에폭: 손실 0.500, 학습 2초, 떼어 둔 제목 정밀도 1.00, 재현율 1.00, F1 1.00 (맞음 {to_find}, 놓침 0, 틀림 0)" in printed


def test_the_training_record_says_what_was_done_and_carries_no_title(repo):
    train(repo, FakeModel(all_right_at(2)))
    saved = record(repo, "train")
    training, held_out = training_split()
    assert (saved["training_titles"], saved["held_out_titles"]) == (len(training), HELD_OUT)
    assert saved["training_titles_tagged"] == sum(bool(example.uppers) for example in training)
    assert saved["held_out_titles_tagged"] == sum(bool(example.uppers) for example in held_out)
    assert saved["training_titles_tagged"] + saved["held_out_titles_tagged"] == 5      # 태그가 있는 제목은 다섯
    assert saved["held_out_docs"] == sorted(example.doc_id for example in held_out)
    assert [epoch["epoch"] for epoch in saved["epochs"]] == [1, 2, 3]
    assert [epoch["loss"] for epoch in saved["epochs"]] == [1.0, 0.5, 0.3333]
    assert saved["epochs"][1]["held_out"]["upper"]["recall"] == 1.0
    assert saved["peak_memory_megabytes"] == 3069
    conditions = saved["conditions"]
    assert conditions["answers_files"] == ["tag_answers_1.toml", "tag_answers_2.toml"] and conditions["round"] == 2
    assert conditions["plan"]["base_model"] == PLAN.base_model and conditions["plan"]["rank"] == PLAN.rank
    assert conditions["lines"] == {"recall": 0.90, "precision": 0.80}
    assert set(conditions["libraries"]) == {"torch", "transformers", "peft", "bitsandbytes"}
    text = record_file(repo, "train").read_text(encoding="utf-8")
    assert not any(document.title in text for document, _, _ in TRAINING)


def test_no_record_is_written_when_told_not_to_save(repo):
    train(repo, FakeModel(all_right_at(1)), save=False)
    assert not (repo / "results").exists()


def test_training_never_reads_the_answers_kept_for_measuring(repo):
    (repo / "configs" / "tag_answers_3.toml").unlink()
    done, _ = train(repo, FakeModel(all_right_at(1)))
    assert done == DONE


@pytest.mark.parametrize("f1_by_epoch, best", [
    ({1: 0.5, 2: 0.9, 3: 0.7}, 2),
    ({1: 0.9, 2: 0.9, 3: 0.7}, 1),        # 같으면 앞의 에폭
    ({3: 0.9, 1: 0.9, 2: 0.9}, 1),        # 적힌 순서가 아니라 에폭 순서로 앞의 것
    ({1: None, 2: 0.1}, 2),               # F1을 낼 수 없던 에폭은 0점
    ({1: None, 2: None}, 1),
])
def test_the_best_epoch(f1_by_epoch, best):
    assert best_epoch(f1_by_epoch) == best


# ── 정답 2벌로 재기 ───────────────────────────────────────────────────────────

def test_measuring_opens_the_adapter_of_the_chosen_epoch(repo):
    done, opener = measure(repo, FakeModel({0: RIGHT_ANSWERS}), 2)
    settings = settings_of(repo)
    assert done == DONE
    assert [(cache, adapter) for _, _, cache, adapter in opener.opened_with] \
        == [(model_cache(settings), adapter_folder(settings, PLAN, 2))]


def test_measuring_the_untuned_model_opens_no_adapter(repo):
    _, opener = measure(repo, FakeModel({0: RIGHT_ANSWERS}), None)
    assert [adapter for _, _, _, adapter in opener.opened_with] == [None]
    assert record(repo, "untuned")["tuned_epoch"] is None


def test_every_title_of_the_second_answers_is_scored_and_the_record_carries_tags_but_no_title(repo, capsys):
    measure(repo, FakeModel({0: RIGHT_ANSWERS | {SNACK.title: "금융"}}), 2)
    saved = record(repo, "epoch-2")
    assert saved["upper"] == {"hit": 3, "missed": 0, "wrong": 1, "precision": 0.75, "recall": 1.0,
                              "f1": pytest.approx(6 / 7)}
    assert (saved["titles"], saved["titles_to_find"], saved["titles_missed"], saved["titles_wrong"]) == (4, 3, 0, 1)
    assert saved["tags"] == {CHIP.doc_id: ["반도체"], SNACK.doc_id: ["금융"], SHIP.doc_id: ["조선"],
                             ROCKET.doc_id: ["우주항공"]}
    assert (saved["tuned_epoch"], saved["passes_line"], saved["conditions"]["answers_files"]) \
        == (2, False, ["tag_answers_3.toml"])
    text = record_file(repo, "epoch-2").read_text(encoding="utf-8")
    assert not any(document.title in text for document, _, _ in MEASURING)
    printed = capsys.readouterr().out
    assert "상위 태그 정밀도 0.75, 재현율 1.00, F1 0.86 (맞음 3, 놓침 0, 틀림 1)" in printed
    assert "찾아야 할 제목 3개 중 놓친 제목 0개, 잘못 끌어온 제목 1개 (전체 4개)" in printed
    assert "선(재현율 0.90 이상, 정밀도 0.80 이상): 넘지 못함" in printed


def test_a_model_that_gets_every_title_right_passes_the_line(repo, capsys):
    measure(repo, FakeModel({0: RIGHT_ANSWERS}), 1)
    assert "선(재현율 0.90 이상, 정밀도 0.80 이상): 넘음" in capsys.readouterr().out
    assert record(repo, "epoch-1")["passes_line"] is True


def test_a_tag_that_is_allowed_is_neither_right_nor_wrong(repo):
    measure(repo, FakeModel({0: RIGHT_ANSWERS | {SHIP.title: "조선, 에너지"}}), 1)
    assert record(repo, "epoch-1")["upper"]["wrong"] == 0


def test_a_tag_the_model_made_up_is_dropped_and_counted(repo, capsys):
    made_up = {SNACK.title: "식품", CHIP.title: "반도체, 전자", SHIP.title: "조선, 배"}
    measure(repo, FakeModel({0: RIGHT_ANSWERS | made_up}), 1)
    saved = record(repo, "epoch-1")
    assert (saved["upper"]["wrong"], saved["unclean_answers"]) == (0, 3)      # 네 제목 가운데 셋
    assert saved["tags"][CHIP.doc_id] == ["반도체"] and saved["tags"][SNACK.doc_id] == []
    assert "버린 말이 있던 답 3개" in capsys.readouterr().out


def test_the_first_title_is_asked_once_more_before_the_clock_starts(repo):
    model = FakeModel({0: RIGHT_ANSWERS})
    measure(repo, model, 1)
    assert model.asked == [CHIP.title] + [document.title for document, _, _ in MEASURING]


def test_measuring_never_reads_the_answers_used_for_training(repo):
    (repo / "configs" / "tag_answers_1.toml").unlink()
    (repo / "configs" / "tag_answers_2.toml").unlink()
    done, _ = measure(repo, FakeModel({0: RIGHT_ANSWERS}), 1)
    assert done == DONE


def test_nothing_is_written_to_the_database(repo):
    db_file = settings_of(repo).db_file
    before = db_file.read_bytes()
    train(repo, FakeModel(all_right_at(1)))
    measure(repo, FakeModel({0: RIGHT_ANSWERS}), 1)
    assert db_file.read_bytes() == before


@pytest.mark.parametrize("counts, passed", [
    (Counts(hit=9, missed=1, wrong=2), True),        # 재현율 0.90, 정밀도 0.82
    (Counts(hit=36, missed=4, wrong=9), True),       # 재현율 0.90, 정밀도 0.80 (두 선에 꼭 닿음)
    (Counts(hit=89, missed=11, wrong=0), False),     # 재현율 0.89
    (Counts(hit=90, missed=10, wrong=23), False),    # 정밀도 0.796
    (Counts(hit=0, missed=5, wrong=0), False),       # 붙인 것이 없어 정밀도를 낼 수 없음
    (Counts(), False),
])
def test_the_line(counts, passed):
    assert passes_line(counts) is passed


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_the_train_command_trains_with_the_fixed_plan(repo, monkeypatch, capsys):
    opener = Opener(FakeModel({1: {}}))
    monkeypatch.setattr(tune_tags, "open_small_model", opener)
    monkeypatch.setattr(tune_tags, "HELD_OUT_COUNT", HELD_OUT)      # 시험용 정답은 8개뿐이다
    assert tune_tags.main(["train", "--no-save"]) == DONE
    assert [plan for plan, _, _, _ in opener.opened_with] == [PLAN]
    assert f"학습에 쓸 제목 {len(TRAINING) - HELD_OUT}개" in capsys.readouterr().out
    assert not (repo / "results").exists()                          # --no-save


def test_the_train_command_cannot_hold_out_more_titles_than_there_are(repo, monkeypatch, capsys):
    """시험용 정답은 8개뿐이라 100개를 떼어 둘 수 없다. 오류로 죽지 않고 까닭을 적고 끝난다."""
    monkeypatch.setattr(tune_tags, "open_small_model", Opener(FakeModel({1: {}})))
    assert tune_tags.main(["train", "--no-save"]) == NOT_DONE
    assert "할 수 없음: 떼어 둘 수는 1 이상이고 전체(8개)보다 작아야 합니다: 100" in capsys.readouterr().out


def test_the_measure_command_measures_with_the_adapter_of_that_epoch(repo, monkeypatch, capsys):
    opener = Opener(FakeModel({0: RIGHT_ANSWERS}))
    monkeypatch.setattr(tune_tags, "open_small_model", opener)
    assert tune_tags.main(["measure", "--epoch", "3", "--no-save"]) == DONE
    assert [adapter for _, _, _, adapter in opener.opened_with] == [adapter_folder(settings_of(repo), PLAN, 3)]
    assert "3에폭의 어댑터" in capsys.readouterr().out
    assert not (repo / "results").exists()                          # --no-save


def test_the_measure_command_can_measure_the_untuned_model(repo, monkeypatch, capsys):
    opener = Opener(FakeModel({0: RIGHT_ANSWERS}))
    monkeypatch.setattr(tune_tags, "open_small_model", opener)
    assert tune_tags.main(["measure", "--untuned", "--no-save"]) == DONE
    assert [adapter for _, _, _, adapter in opener.opened_with] == [None]
    assert "미세 조정하지 않은 모델" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [
    [], ["measure"], ["measure", "--epoch", "0"], ["measure", "--epoch", str(PLAN.epochs + 1)],
    ["measure", "--epoch", "1", "--untuned"], ["train", "--epoch", "1"], ["polish"],
])
def test_the_command_refuses_arguments_it_does_not_know(repo, arguments):
    with pytest.raises(SystemExit) as stopped:
        tune_tags.main(arguments)
    assert stopped.value.code == 2


def test_the_last_epoch_is_accepted(repo, monkeypatch):
    monkeypatch.setattr(tune_tags, "open_small_model", Opener(FakeModel({0: RIGHT_ANSWERS})))
    assert tune_tags.main(["measure", "--epoch", str(PLAN.epochs), "--no-save"]) == DONE


def test_the_fetch_command_fetches_the_base_model_of_the_plan_into_the_model_cache(repo, monkeypatch, capsys):
    fetched = []
    monkeypatch.setattr(tune_tags, "fetch_base_model", lambda plan, cache: fetched.append((plan, cache)) or cache)
    assert tune_tags.main(["fetch"]) == DONE
    assert fetched == [(PLAN, model_cache(settings_of(repo)))]
    assert "모델을 받아 둔 곳" in capsys.readouterr().out


@pytest.mark.parametrize("problem, said", [
    (TuningLibrariesMissing("학습에 쓰는 라이브러리가 없습니다 (torch)"), "학습에 쓰는 라이브러리가 없습니다 (torch)"),
    (SmallModelNotFetched("어댑터 폴더가 없습니다: epoch-3"), "어댑터 폴더가 없습니다: epoch-3"),
])
def test_a_model_that_cannot_be_opened_is_reported_not_raised(repo, monkeypatch, capsys, problem, said):
    def cannot_open(*arguments):
        raise problem
    monkeypatch.setattr(tune_tags, "open_small_model", cannot_open)
    assert tune_tags.main(["measure", "--epoch", "3"]) == NOT_DONE
    assert f"[태그 미세 조정] 할 수 없음: {said}" in capsys.readouterr().out
    assert not (repo / "results").exists()


def test_a_missing_database_is_reported_not_raised(repo, capsys):
    settings_of(repo).db_file.unlink()
    assert tune_tags.main(["measure", "--untuned"]) == NOT_DONE
    assert "할 수 없음: DB가 없습니다" in capsys.readouterr().out


def forget_one_title(repo, document) -> None:
    """DB에서 문서 하나를 지운다. 정답은 그대로 둔다."""
    conn = connect(settings_of(repo).db_file)
    conn.execute("DELETE FROM document WHERE doc_id = ?", (document.doc_id,))
    conn.commit()
    conn.close()


def test_training_stops_when_one_answer_has_no_title_in_the_database(repo, monkeypatch, capsys):
    """있는 제목만으로 학습하면 미리 정한 것보다 적은 제목으로 학습하게 된다. 조용히 넘어가지 않고 멈춘다."""
    forget_one_title(repo, TRAINING[0][0])
    opener = Opener(FakeModel(all_right_at(1)))
    monkeypatch.setattr(tune_tags, "open_small_model", opener)
    monkeypatch.setattr(tune_tags, "HELD_OUT_COUNT", HELD_OUT)
    assert tune_tags.main(["train"]) == NOT_DONE
    said = capsys.readouterr().out
    assert f"할 수 없음: 정답 tag_answers_1.toml의 {FIRST_ANSWERS}개 가운데 1개는 제목이 이 DB에 없습니다" in said
    assert opener.opened_with == [] and not (repo / "results").exists() and not (repo / "artifacts").exists()


def test_measuring_stops_when_one_answer_has_no_title_in_the_database(repo, monkeypatch, capsys):
    """있는 제목만으로 재면 다른 방식의 점수와 견줄 수 없는 숫자가 나온다."""
    forget_one_title(repo, SNACK)
    opener = Opener(FakeModel({0: RIGHT_ANSWERS}))
    monkeypatch.setattr(tune_tags, "open_small_model", opener)
    assert tune_tags.main(["measure", "--untuned"]) == NOT_DONE
    assert f"정답 tag_answers_3.toml의 {len(MEASURING)}개 가운데 1개는 제목이 이 DB에 없습니다" in capsys.readouterr().out
    assert opener.opened_with == [] and not (repo / "results").exists()


def test_training_stops_when_a_title_of_the_second_answers_is_missing_too(repo, monkeypatch, capsys):
    """학습에 쓰는 정답은 두 벌이다. 둘째 벌의 제목이 없어도 멈추고, 어느 벌인지 말한다."""
    forget_one_title(repo, TRAINING[-1][0])
    monkeypatch.setattr(tune_tags, "open_small_model", Opener(FakeModel(all_right_at(1))))
    monkeypatch.setattr(tune_tags, "HELD_OUT_COUNT", HELD_OUT)
    assert tune_tags.main(["train"]) == NOT_DONE
    assert (f"정답 tag_answers_2.toml의 {len(TRAINING) - FIRST_ANSWERS}개 가운데 1개는 제목이 이 DB에 없습니다"
            in capsys.readouterr().out)


def test_the_same_document_in_two_answers_is_refused(repo, monkeypatch, capsys):
    """같은 제목이 학습에 두 번 들어가거나, 떼어 둔 쪽과 학습 쪽에 함께 들어가는 것을 막는다."""
    configs = repo / "configs"
    fingerprint = load_tags(configs / "tags.toml").fingerprint
    overlapping = answers_text(fingerprint, TRAINING[FIRST_ANSWERS - 1:])      # 1벌의 마지막 문서가 2벌에도 있다
    (configs / "tag_answers_2.toml").write_text(overlapping, encoding="utf-8")
    opener = Opener(FakeModel(all_right_at(1)))
    monkeypatch.setattr(tune_tags, "open_small_model", opener)
    assert tune_tags.main(["train"]) == NOT_DONE
    assert "할 수 없음: 같은 문서가 정답 두 벌에 들어 있습니다: tag_answers_1.toml, tag_answers_2.toml" \
        in capsys.readouterr().out
    assert opener.opened_with == []


def test_both_training_answers_are_learned_from(repo):
    """1벌의 제목과 2벌의 제목이 모두 학습이나 떼어 둔 쪽에 들어간다."""
    model = FakeModel(all_right_at(1))
    train(repo, model)
    used = {example.title for example in model.tuned_with} | set(model.asked)
    assert used == {document.title for document, _, _ in TRAINING}


def test_the_second_round_learns_from_two_answers_and_measures_a_third():
    assert (tune_tags.ROUND, tune_tags.TRAINING_ANSWERS, tune_tags.MEASURING_ANSWERS) == (2, (1, 2), (3,))
    assert (tune_tags._sets((1, 2)), tune_tags._sets((3,))) == ("1벌과 2벌", "3벌")


def test_a_title_missing_from_the_other_answers_does_not_stop_the_command(repo):
    """학습은 재는 정답의 제목이 없어도 되고, 재기는 학습에 쓰는 정답의 제목이 없어도 된다."""
    forget_one_title(repo, SNACK)
    assert train(repo, FakeModel(all_right_at(1)))[0] == DONE
    forget_one_title(repo, TRAINING[0][0])
    conn = connect(settings_of(repo).db_file)
    add_document(conn, SNACK, raw_key=SNACK.doc_id)
    conn.close()
    assert measure(repo, FakeModel({0: RIGHT_ANSWERS}), None)[0] == DONE


# ── 학습용 라이브러리가 없는 실행 환경 ────────────────────────────────────────

@pytest.mark.skipif(importlib.util.find_spec("torch") is not None, reason="학습용 라이브러리가 있는 실행 환경")
def test_opening_the_real_model_without_the_libraries_says_which_environment_to_use(repo):
    settings = settings_of(repo)
    with pytest.raises(TuningLibrariesMissing, match="학습용 실행 환경"):
        open_small_model(PLAN, load_tags(settings.tags_file), model_cache(settings))


def test_the_plan_names_one_model_at_one_revision():
    assert (PLAN.base_model, len(PLAN.revision)) == ("Qwen/Qwen2.5-1.5B-Instruct", 40)
