"""고르는 자료에서 태그를 붙이는 설계들을 견주는 명령. 분류 모델은 가짜를 쓴다.

회사와 제목, 점수, LLM에 묻는 방식의 답은 모두 시험용으로 지어낸 것이다.
"""
import hashlib
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.tag_designs import DESIGN_KINDS, MEAN, NGRAM, NGRAM_LLM, NGRAM_WORDS, VECTOR, TagDesign, upper_only
from kmec.domain.tags import Tag, load_tags
from kmec.evaluate.tag_scores import Counts
from kmec.pipelines import choose_tag_design as command
from kmec.pipelines.choose_tag_design import (
    DONE,
    GATE_PRECISION,
    GATE_RECALL,
    NOT_DONE,
    SURE_FROM,
    UNSURE_FROM,
    CrossCheck,
    LlmAnswersMissing,
    TriedDesign,
    Verdict,
    best_over_line,
    cross_checks,
    designs_to_try,
    judge,
    passes_gate,
    run_choosing,
    stored_llm_tags,
    title_signals,
    try_design,
)
from kmec.pipelines.tag_measuring import CHOOSING_ANSWERS, load_titled_answers
from kmec.pipelines.train_tag_classifier import CHOICE_FILE, THRESHOLDS, classifier_folder
from kmec.store.db import add_document, connect
from tag_fixtures import tag_answers_text

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 30, 3, 0, tzinfo=timezone.utc)      # 한국 날짜로 2026-12-30
A_DAY = date(2026, 1, 12)
NGRAM_PLAN = {"features": "ngram", "hidden": 0, "l2": 1e-06, "learning_rate": 0.05, "steps": 1000, "seed": 0}


def news(number: int, title: str) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001", "가나다",
                    title, A_DAY)


CHIP, SNACK, SHIP, ROCKET = (news(1, "타파, 반도체 증산"), news(2, "하하, 라면 값 인상"),
                             news(3, "거너, 새 배 넉 척 인도"), news(4, "더러, 발사 시험 성공"))
BANK, ARMS = news(11, "버서, 금융 지주 실적"), news(12, "어저, 방산 수출 계약")
# 고르는 자료: 문서, 꼭 붙어야 하는 태그, 붙어도 되는 태그
THIRD = [(CHIP, ["반도체"], []), (SNACK, [], []), (SHIP, ["조선"], []), (ROCKET, ["우주항공"], [])]
FOURTH = [(BANK, ["금융"], []), (ARMS, ["방산"], [])]
# 가짜 분류 모델이 내는 점수. 적지 않은 태그는 0점이다
SCORES = {
    "ngram": {CHIP.title: {"반도체": 0.6}, SNACK.title: {"금융": 0.12}, SHIP.title: {"조선": 0.12},
              ROCKET.title: {"우주항공": 0.04, "금융": 0.04}, BANK.title: {"금융": 0.6}, ARMS.title: {"방산": 0.04}},
    "vector": {CHIP.title: {"반도체": 0.6}, SHIP.title: {"조선": 0.4}, ROCKET.title: {"우주항공": 0.4},
               BANK.title: {"금융": 0.4}, ARMS.title: {"방산": 0.4, "금융": 0.4}},
}
# LLM에 묻는 방식이 붙였다고 적어 둔 태그. 다섯 개를 모두 맞힌다. 반도체에는 세부 태그까지 붙어 있다
LLM_TAGS = {CHIP: ["반도체/시험용세부"], SNACK: [], SHIP: ["조선"], ROCKET: ["우주항공"], BANK: ["금융"], ARMS: ["방산"]}
# 위 점수와 답으로 손으로 센 것 (맞음, 놓침, 틀림):
#  글자 조각 모델만: 0.03에서 (5, 0, 2), 0.05와 0.1에서 (3, 2, 1). 선을 넘는 값이 없다.
#  문장 벡터 모델만: 0.4 이하에서 (5, 0, 1). 정밀도 0.83, 재현율 1.
#  점수 평균: 0.05 이하에서 (5, 0, 2), 0.1 ~ 0.2에서 (5, 0, 1).
#  애매한 제목을 맡김: 애매한 구간이 0.03에서 시작하면 제목 넷을 맡기고 (5, 0, 0).


class FakeModel:
    def __init__(self, features: str, upper_names):
        self.features, self.upper_names = features, upper_names

    def scores(self, titles):
        return [{name: SCORES[self.features].get(title, {}).get(name, 0.0) for name in self.upper_names}
                for title in titles]


class Opener:
    """학습기를 여는 함수의 가짜. 어느 방식으로 열어 어느 폴더의 모델을 읽었는지 적어 둔다."""

    def __init__(self):
        self.loaded: list[tuple[str, str]] = []

    def __call__(self, features, tag_set, settings):
        opener = self

        class Trainer:
            def load(self, folder):
                opener.loaded.append((features, folder.name))
                return FakeModel(features, tag_set.upper_names)

        return Trainer()


def write_llm_answers(settings, day: str, number: int, runs: list[dict], tag_set=None) -> Path:
    """LLM에 묻는 방식으로 재어 둔 결과 파일을 흉내 낸다. runs 는 잰 차례대로의 (문서 → 태그 글들)."""
    tag_set = tag_set or load_tags(settings.tags_file)
    path = command.methods_result_file(settings.results_dir, day, number, settings.llm.model,
                                       settings.tags.prompt_version, ["F"])
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"conditions": {"tag_set": {"fingerprint": tag_set.fingerprint,
                                         "words_fingerprint": tag_set.words_fingerprint}},
              "runs": [{"method": "F", "tags": {document.doc_id: names for document, names in run.items()}}
                       for run in runs]}
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return path


def llm_run(answers) -> dict:
    return {document: LLM_TAGS[document] for document, _, _ in answers}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 고르는 정답 두 벌을 시험용으로 바꾸고 그 문서를 DB에 넣는다."""
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs, ignore=shutil.ignore_patterns("local.toml"))
    fingerprint = load_tags(configs / "tags.toml").fingerprint
    for number, answers in ((3, THIRD), (4, FOURTH)):
        (configs / f"tag_answers_{number}.toml").write_text(tag_answers_text(fingerprint, answers), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    settings = load_settings(configs)
    conn = connect(settings.db_file)
    for document, _, _ in THIRD + FOURTH:
        add_document(conn, document, raw_key=document.doc_id)
    conn.commit()
    conn.close()
    for name in command.SCORE_MODELS.values():
        classifier_folder(settings, name).mkdir(parents=True)
    (classifier_folder(settings, "ngram-both") / CHOICE_FILE).write_text(
        json.dumps({"plan": NGRAM_PLAN, "threshold": 0.15}), encoding="utf-8")
    write_llm_answers(settings, "2026-12-27", 3, [llm_run(THIRD)])
    write_llm_answers(settings, "2026-12-29", 4, [llm_run(FOURTH)])
    return tmp_path / "repo"


def settings_of(repo):
    return load_settings(repo / "configs")


def choosing_of(repo):
    return load_titled_answers(settings_of(repo), CHOOSING_ANSWERS)


def signals_of(repo, opener=None):
    settings, loaded = settings_of(repo), choosing_of(repo)
    llm_tags = {}
    for number in CHOOSING_ANSWERS:
        llm_tags.update(stored_llm_tags(settings, number, loaded.tag_set, doc_ids_of(repo, number))[1])
    return title_signals(settings, loaded, opener or Opener(), llm_tags)


def doc_ids_of(repo, number: int) -> list[str]:
    return [item.answer.doc_id for item in load_titled_answers(settings_of(repo), (number,)).titled]


def answers_of(repo) -> dict:
    return {number: [item.answer for item in load_titled_answers(settings_of(repo), (number,)).titled]
            for number in CHOOSING_ANSWERS}


def record_of(repo) -> dict:
    return json.loads((repo / "results" / "2026-12-30-tag-designs" / "choose.json").read_text(encoding="utf-8"))


def counts(hit: int, missed: int, wrong: int) -> Counts:
    return Counts(hit=hit, missed=missed, wrong=wrong)


# ── 견줘 보는 것 ──────────────────────────────────────────────────────────────

def test_the_designs_to_try_are_every_plain_threshold_and_every_unsure_band():
    designs = designs_to_try()
    for kind in (NGRAM, VECTOR, MEAN, NGRAM_WORDS):
        assert [one.threshold for one in designs if one.kind == kind] == list(THRESHOLDS)
    handing = [(one.unsure_from, one.threshold) for one in designs if one.kind == NGRAM_LLM]
    assert handing == [(unsure, sure) for unsure in UNSURE_FROM for sure in SURE_FROM]
    assert handing[0] == (0.03, 0.15) and len(designs) == 4 * len(THRESHOLDS) + len(handing)
    assert {one.kind for one in designs} == set(DESIGN_KINDS)
    assert designs[0] == TagDesign(NGRAM, THRESHOLDS[0]) and designs[-1].kind == NGRAM_LLM


# ── LLM에 묻는 방식이 적어 둔 답 ──────────────────────────────────────────────

def test_the_stored_llm_tags_are_upper_tags_only(repo):
    settings = settings_of(repo)
    file, tags = stored_llm_tags(settings, 3, load_tags(settings.tags_file), doc_ids_of(repo, 3))
    assert file.parent.name == "2026-12-27-tag-methods"
    assert tags == {CHIP.doc_id: {Tag("반도체")}, SNACK.doc_id: frozenset(), SHIP.doc_id: {Tag("조선")},
                    ROCKET.doc_id: {Tag("우주항공")}}


def test_the_newest_file_and_its_first_run_are_read(repo):
    settings = settings_of(repo)
    write_llm_answers(settings, "2026-12-20", 3, [{document: ["금융"] for document, _, _ in THIRD}])
    second_run = {document: ["방산"] for document, _, _ in THIRD}
    newest = write_llm_answers(settings, "2026-12-28", 3, [llm_run(THIRD), second_run])
    file, tags = stored_llm_tags(settings, 3, load_tags(settings.tags_file), doc_ids_of(repo, 3))
    assert file == newest and tags[SHIP.doc_id] == {Tag("조선")}


def test_only_the_asked_documents_come_back(repo):
    settings = settings_of(repo)
    _, tags = stored_llm_tags(settings, 3, load_tags(settings.tags_file), [SHIP.doc_id])
    assert set(tags) == {SHIP.doc_id}


def test_without_stored_llm_answers_the_command_says_what_to_run(repo, capsys):
    shutil.rmtree(repo / "results" / "2026-12-29-tag-methods")
    assert command.main([]) == NOT_DONE
    out = capsys.readouterr().out
    assert "태그 정답 4벌" in out and "compare_tag_methods --answers 4 --methods F" in out


def test_llm_answers_from_another_tag_set_are_refused(repo):
    settings = settings_of(repo)
    tag_set = load_tags(settings.tags_file)

    class Changed:
        fingerprint, words_fingerprint = tag_set.fingerprint, "000000000000"

    write_llm_answers(settings, "2026-12-28", 3, [llm_run(THIRD)], Changed)
    with pytest.raises(LlmAnswersMissing, match="바뀌었습니다"):
        stored_llm_tags(settings, 3, tag_set, doc_ids_of(repo, 3))
    Changed.fingerprint, Changed.words_fingerprint = "000000000000", tag_set.words_fingerprint
    write_llm_answers(settings, "2026-12-28", 3, [llm_run(THIRD)], Changed)
    with pytest.raises(LlmAnswersMissing, match="바뀌었습니다"):
        stored_llm_tags(settings, 3, tag_set, doc_ids_of(repo, 3))


def test_an_answer_missing_for_a_document_is_refused(repo):
    settings = settings_of(repo)
    write_llm_answers(settings, "2026-12-28", 3, [llm_run(THIRD[:-1])])
    with pytest.raises(LlmAnswersMissing, match="문서 1개"):
        stored_llm_tags(settings, 3, load_tags(settings.tags_file), doc_ids_of(repo, 3))


# ── 제목마다 볼 것 ────────────────────────────────────────────────────────────

def test_the_signals_come_from_the_two_kept_models_the_word_rule_and_the_stored_answers(repo):
    opener = Opener()
    signals = signals_of(repo, opener)
    tag_set = load_tags(settings_of(repo).tags_file)
    assert opener.loaded == [("ngram", "ngram-both"), ("vector", "vector-both")]
    assert set(signals) == {document.doc_id for document, _, _ in THIRD + FOURTH}
    ship, arms, chip = signals[SHIP.doc_id], signals[ARMS.doc_id], signals[CHIP.doc_id]
    assert (ship.ngram_scores["조선"], ship.vector_scores["조선"]) == (0.12, 0.4)
    assert (arms.ngram_scores["금융"], arms.vector_scores["금융"]) == (0.0, 0.4)
    assert chip.llm_tags == {Tag("반도체")} and Tag("반도체") in chip.word_tags
    for document, _, _ in THIRD + FOURTH:
        assert signals[document.doc_id].word_tags == upper_only(tag_set.tags_named_in(document.title))


def test_without_a_kept_model_the_command_says_to_train_first(repo, monkeypatch, capsys):
    shutil.rmtree(classifier_folder(settings_of(repo), "vector-both"))
    monkeypatch.setattr(command, "open_trainer", Opener())
    assert command.main([]) == NOT_DONE
    assert "train --features vector --labels both" in capsys.readouterr().out


# ── 세기 ──────────────────────────────────────────────────────────────────────

def test_a_design_is_counted_in_each_answer_set_and_in_all(repo):
    signals, answers = signals_of(repo), answers_of(repo)
    plain = try_design(TagDesign(NGRAM, 0.03), answers, signals)
    assert plain.by_answers == {3: counts(3, 0, 2), 4: counts(2, 0, 0)}
    assert plain.counts == counts(5, 0, 2) and plain.handed_over == 0
    assert try_design(TagDesign(NGRAM, 0.05), answers, signals).counts == counts(3, 2, 1)
    assert try_design(TagDesign(VECTOR, 0.4), answers, signals).by_answers == {3: counts(3, 0, 0), 4: counts(2, 0, 1)}
    assert try_design(TagDesign(MEAN, 0.05), answers, signals).counts == counts(5, 0, 2)
    assert try_design(TagDesign(MEAN, 0.2), answers, signals).counts == counts(5, 0, 1)


def test_handing_over_counts_the_titles_given_to_the_llm_method(repo):
    signals, answers = signals_of(repo), answers_of(repo)
    wide = try_design(TagDesign(NGRAM_LLM, 0.15, 0.03), answers, signals)
    assert (wide.counts, wide.handed_over) == (counts(5, 0, 0), 4)
    narrow = try_design(TagDesign(NGRAM_LLM, 0.15, 0.05), answers, signals)
    assert (narrow.counts, narrow.handed_over) == (counts(3, 2, 0), 2)


def test_with_a_threshold_nothing_reaches_the_words_design_equals_the_word_rule_alone(repo):
    signals, answers = signals_of(repo), answers_of(repo)
    words_alone = command.counts_by_answers(answers, {doc_id: one.word_tags for doc_id, one in signals.items()})
    assert try_design(TagDesign(NGRAM_WORDS, 0.7), answers, signals).by_answers == words_alone
    assert try_design(TagDesign(NGRAM, 0.7), answers, signals).counts == counts(0, 5, 0)
    assert command.in_all(words_alone).hit >= 1


# ── 고르기와 문 ───────────────────────────────────────────────────────────────

def tried(threshold: float, third: Counts, fourth: Counts, kind: str = NGRAM) -> TriedDesign:
    return TriedDesign(TagDesign(kind, threshold), {3: third, 4: fourth}, 0)


def test_the_best_is_the_highest_f1_among_those_over_the_line():
    high_f1_under_line = tried(0.1, counts(89, 11, 0), counts(0, 0, 0))      # 재현율 0.89
    over = tried(0.2, counts(90, 10, 20), counts(0, 0, 0))                    # 0.82 / 0.90
    better = tried(0.3, counts(95, 5, 10), counts(0, 0, 0))
    assert best_over_line([high_f1_under_line, over, better]) == better
    assert best_over_line([high_f1_under_line, over]) == over
    assert best_over_line([high_f1_under_line]) is None and best_over_line([]) is None
    more_found_but_more_wrong = tried(0.4, counts(96, 4, 23), counts(0, 0, 0))   # 재현율은 더 높고 F1은 더 낮다
    assert best_over_line([more_found_but_more_wrong, better]) == better


def test_low_precision_is_under_the_line_too():
    assert best_over_line([tried(0.1, counts(79, 0, 21), counts(0, 0, 0))]) is None
    assert best_over_line([tried(0.1, counts(80, 0, 20), counts(0, 0, 0))]) is not None


def test_on_a_tie_the_earlier_one_is_chosen():
    first, second = tried(0.1, counts(9, 1, 1), counts(0, 0, 0)), tried(0.2, counts(9, 1, 1), counts(0, 0, 0))
    assert best_over_line([first, second]) == first


def test_the_best_can_be_chosen_from_one_answer_set_alone():
    good_on_third = tried(0.1, counts(10, 0, 0), counts(0, 10, 0))
    good_on_fourth = tried(0.2, counts(0, 10, 0), counts(10, 0, 0))
    assert best_over_line([good_on_third, good_on_fourth], command._in_answers(3)) == good_on_third
    assert best_over_line([good_on_third, good_on_fourth], command._in_answers(4)) == good_on_fourth
    assert best_over_line([good_on_third, good_on_fourth]) is None           # 전체로는 둘 다 재현율 0.5


def test_the_gate_asks_for_more_than_the_line():
    exact = counts(1909, 166, 391)            # 재현율 0.92, 정밀도 0.83 꼭 그 값
    assert (exact.recall, exact.precision) == (GATE_RECALL, GATE_PRECISION) and passes_gate(exact)
    assert not passes_gate(counts(1908, 167, 391))       # 재현율이 모자람
    assert not passes_gate(counts(1909, 166, 392))       # 정밀도가 모자람
    assert not passes_gate(counts(0, 0, 0))              # 낼 수 없으면 넘지 못한 것
    assert command.passes_line(counts(1908, 167, 392))   # 선은 넘지만 문은 넘지 못하는 자리


def test_each_answer_set_picks_a_value_that_is_then_counted_on_the_other():
    one = tried(0.1, counts(10, 0, 0), counts(5, 5, 0))       # 3벌에서 가장 좋지만 4벌에서는 선 아래
    other = tried(0.2, counts(9, 1, 0), counts(10, 0, 0))     # 4벌에서 가장 좋고 3벌에서도 선을 넘음
    checks = cross_checks([one, other], (3, 4))
    assert checks == [CrossCheck(3, 4, one.design, counts(5, 5, 0)), CrossCheck(4, 3, other.design, counts(9, 1, 0))]
    assert [check.holds for check in checks] == [False, True]


def test_an_answer_set_with_nothing_over_the_line_picks_nothing():
    only = tried(0.1, counts(5, 5, 0), counts(10, 0, 0))
    checks = cross_checks([only], (3, 4))
    assert checks[0] == CrossCheck(3, 4, None, None) and not checks[0].holds
    assert checks[1] == CrossCheck(4, 3, only.design, counts(5, 5, 0)) and not checks[1].holds


def test_the_gate_opens_only_with_the_gate_values_and_both_cross_checks():
    strong = tried(0.1, counts(10, 0, 0), counts(10, 0, 0))
    assert judge(NGRAM, [strong], (3, 4)).opens_gate
    held = CrossCheck(3, 4, strong.design, counts(10, 0, 0))
    broken = CrossCheck(4, 3, strong.design, counts(5, 5, 0))
    assert Verdict(NGRAM, strong, [held, held]).opens_gate
    assert not Verdict(NGRAM, strong, [held, broken]).opens_gate
    assert not Verdict(NGRAM, None, [held, held]).opens_gate
    over_line_only = tried(0.1, counts(91, 9, 0), counts(0, 0, 0))            # 재현율 0.91: 선은 넘고 문은 못 넘음
    assert not Verdict(NGRAM, over_line_only, [held, held]).opens_gate
    assert command._verdict_record(Verdict(NGRAM, over_line_only, [held, held]), {})["passes_gate"] is False
    assert command._verdict_record(Verdict(NGRAM, strong, [held, broken]), {})["passes_gate"] is True


def test_a_design_is_judged_by_its_own_kind_only():
    weak = tried(0.1, counts(5, 5, 0), counts(5, 5, 0), NGRAM)
    strong = tried(0.1, counts(10, 0, 0), counts(10, 0, 0), VECTOR)
    assert judge(NGRAM, [weak, strong], (3, 4)).chosen is None
    assert judge(VECTOR, [weak, strong], (3, 4)).chosen == strong


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def chosen_of(record: dict, kind: str) -> dict:
    return next(verdict for verdict in record["verdicts"] if verdict["kind"] == kind)


def test_the_run_judges_every_design_and_says_which_open_the_gate(repo, capsys):
    assert run_choosing(settings_of(repo), Opener(), now=lambda: NOW) == DONE
    out = capsys.readouterr().out
    assert "제목 6개, 꼭 붙어야 하는 상위 태그 5개" in out and "성과가 아니다" in out
    assert "글자 조각 모델만: 선을 함께 넘은 값이 없음" in out
    assert "방식 F에 맡긴 제목 4개 / 6개 (67%)" in out
    assert "문을 넘은 설계: 애매한 제목만 방식 F에 맡김" in out
    assert "결과를 적은 곳: results/2026-12-30-tag-designs/choose.json" in out

    record = record_of(repo)
    assert [verdict["kind"] for verdict in record["verdicts"]] == list(DESIGN_KINDS)
    assert chosen_of(record, NGRAM)["chosen"] is None and chosen_of(record, NGRAM)["tags"] is None
    vector = chosen_of(record, VECTOR)
    assert vector["chosen"]["design"] == {"kind": VECTOR, "threshold": 0.03, "unsure_from": None}
    assert (vector["passes_gate"], vector["opens_gate"]) == (True, False)     # 엇갈려 보면 4벌에서 정밀도가 낮다
    assert [(check["chosen_on"], check["checked_on"], check["holds"]) for check in vector["cross_checks"]] == [
        (3, 4, False), (4, 3, False)]
    assert vector["cross_checks"][1]["design"] is None
    assert vector["tags"][ARMS.doc_id] == ["금융", "방산"]            # 고른 설계가 붙인 태그다. 방식 F의 답이 아니다
    assert chosen_of(record, MEAN)["chosen"]["design"]["threshold"] == 0.1
    handing = chosen_of(record, NGRAM_LLM)
    assert handing["chosen"]["design"] == {"kind": NGRAM_LLM, "threshold": 0.15, "unsure_from": 0.03}
    assert (handing["chosen"]["handed_over"], handing["opens_gate"]) == (4, True)
    assert handing["chosen"]["by_answers"]["4"]["hit"] == 2
    assert handing["tags"][ROCKET.doc_id] == ["우주항공"] and handing["tags"][SNACK.doc_id] == []


def test_the_record_says_what_it_was_counted_with_and_holds_no_title(repo):
    run_choosing(settings_of(repo), Opener(), now=lambda: NOW)
    record = record_of(repo)
    conditions = record["conditions"]
    assert conditions["answers_files"] == ["tag_answers_3.toml", "tag_answers_4.toml"] and conditions["titles"] == 6
    assert conditions["score_models"] == {"ngram-both": NGRAM_PLAN, "vector-both": None}
    assert [Path(name).parent.name for name in conditions["llm_answers_files"]] == [
        "2026-12-27-tag-methods", "2026-12-29-tag-methods"]
    assert conditions["gate"] == {"recall": 0.92, "precision": 0.83}
    assert conditions["lines"] == {"recall": 0.90, "precision": 0.80}
    assert record["needed_uppers"] == 5 and len(record["tried"]) == len(designs_to_try())
    assert record["baselines"]["llm"]["upper"]["hit"] == 5 and record["baselines"]["llm"]["by_answers"]["3"]["hit"] == 3
    text = (repo / "results" / "2026-12-30-tag-designs" / "choose.json").read_text(encoding="utf-8")
    for document, _, _ in THIRD + FOURTH:
        assert document.title not in text


def test_no_save_writes_no_result(repo):
    assert run_choosing(settings_of(repo), Opener(), save=False, now=lambda: NOW) == DONE
    assert not (repo / "results" / "2026-12-30-tag-designs").exists()


def test_the_database_is_left_as_it_was(repo):
    db_file = settings_of(repo).db_file
    before = hashlib.sha256(db_file.read_bytes()).hexdigest()
    run_choosing(settings_of(repo), Opener(), now=lambda: NOW)
    assert hashlib.sha256(db_file.read_bytes()).hexdigest() == before


def test_the_command_runs_with_the_real_opener_name_and_saves_by_default(repo, monkeypatch, capsys):
    opener = Opener()
    monkeypatch.setattr(command, "open_trainer", opener)
    assert command.main([]) == DONE
    assert opener.loaded == [("ngram", "ngram-both"), ("vector", "vector-both")]
    assert list((repo / "results").glob("*-tag-designs/choose.json"))
    assert command.main(["--no-save"]) == DONE
    assert "결과를 적은 곳" not in capsys.readouterr().out.split("문을 넘은 설계")[-1]
