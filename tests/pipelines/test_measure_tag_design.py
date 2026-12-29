"""고른 설계를 재는 정답으로 한 번 재는 명령.

분류 모델과 LLM의 답은 가짜를 쓴다. 가짜가 내는 점수와 답은 아래에 적어 두었고, 맞음, 놓침, 틀림은 손으로 센 것과 견준다.
"""
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.tag_designs import MEAN, NGRAM, VECTOR, TagDesign, upper_only
from kmec.domain.tags import Tag, load_tags
from kmec.evaluate.tag_scores import Counts
from kmec.pipelines import measure_tag_design as command
from kmec.pipelines.measure_tag_design import (
    CHOSEN,
    MEASURED,
    NEAR,
    NOT_MEASURED,
    OVER,
    REFERENCES,
    UNDER,
    measure_design,
    measure_references,
    run_measuring,
    verdict_of,
)
from kmec.pipelines.tag_measuring import FINAL_ANSWERS, load_titled_answers
from kmec.pipelines.train_tag_classifier import CHOICE_FILE, classifier_folder
from kmec.store.db import add_document, connect
from tag_design_fakes import ScoreOpener, write_llm_answers
from tag_fixtures import tag_answers_text

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 30, 3, 0, tzinfo=timezone.utc)      # 한국 날짜로 2026-12-30
A_DAY = date(2026, 1, 12)
VECTOR_PLAN = {"features": "vector", "hidden": 64, "l2": 1e-05, "learning_rate": 0.05, "steps": 500, "seed": 0}


def news(number: int, title: str) -> Document:
    return Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001", "가나다",
                    title, A_DAY)


CHIP, SNACK, SHIP = news(1, "타파, 반도체 증산"), news(2, "하하, 라면 값 인상"), news(3, "거너, 새 배 넉 척 인도")
ROCKET, BANK, ARMS = news(4, "더러, 발사 시험 성공"), news(5, "버서, 지주 실적 발표"), news(6, "어저, 수출 계약")
# 재는 정답: 문서, 꼭 붙어야 하는 태그, 붙어도 되는 태그. 꼭 붙어야 하는 상위 태그는 다섯 개다
FIFTH = [(CHIP, ["반도체"], []), (SNACK, [], []), (SHIP, ["조선"], []), (ROCKET, ["우주항공"], []),
         (BANK, ["금융"], []), (ARMS, ["방산"], ["금융"])]
# 가짜 분류 모델이 내는 점수. 적지 않은 태그는 0점이다
SCORES = {
    "ngram": {CHIP.title: {"반도체": 0.6}, SNACK.title: {"금융": 0.3}, SHIP.title: {"조선": 0.1},
              ROCKET.title: {"우주항공": 0.04}, ARMS.title: {"방산": 0.5}},
    "vector": {CHIP.title: {"반도체": 0.6}, SNACK.title: {"금융": 0.2}, SHIP.title: {"조선": 0.4},
               ROCKET.title: {"우주항공": 0.3}, BANK.title: {"금융": 0.6}, ARMS.title: {"방산": 0.1, "금융": 0.5}},
}
# LLM에 묻는 방식이 붙였다고 적어 둔 태그. 다섯 개를 모두 맞힌다. 반도체에는 세부 태그까지 붙어 있다
LLM_TAGS = {CHIP: ["반도체/시험용세부"], SNACK: [], SHIP: ["조선"], ROCKET: ["우주항공"], BANK: ["금융"], ARMS: ["방산"]}
# 위 점수와 답으로 손으로 센 것 (맞음, 놓침, 틀림):
#  점수 평균, 기준값 0.2: 반도체 0.6, 조선 0.25, 금융 0.3, 방산 0.3을 맞히고 우주항공 0.17을 놓친다.
#    라면 제목의 금융 0.25가 틀림이다. 방산 제목의 금융 0.25는 붙어도 되는 태그라 세지 않는다. (4, 1, 1)
#  글자 조각 모델만, 기준값 0.1: 반도체, 조선, 방산을 맞히고 우주항공과 금융을 놓친다. 라면의 금융이 틀림. (3, 2, 1)
#  문장 벡터 모델만, 기준값 0.5: 반도체와 금융만 맞힌다. (2, 3, 0)
#  방식 F: (5, 0, 0). 판정은 넘음이고, 나머지는 모두 못 넘음이다.
#  고른 설계와 방식 F를 짝지으면: 둘 다 맞힘 4, 고른 설계만 0, F만 1(우주항공), 둘 다 놓침 0
#  고른 설계와 글자 조각 모델만을 짝지으면: 둘 다 맞힘 3, 고른 설계만 1(금융), 글자 조각만 0, 둘 다 놓침 1(우주항공)


def Opener() -> ScoreOpener:
    """위의 점수를 내는 가짜 분류 모델을 여는 함수."""
    return ScoreOpener(SCORES)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 재는 정답을 시험용으로 바꾸고 그 문서를 DB에 넣는다."""
    configs = tmp_path / "repo" / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs, ignore=shutil.ignore_patterns("local.toml"))
    fingerprint = load_tags(configs / "tags.toml").fingerprint
    (configs / "tag_answers_5.toml").write_text(tag_answers_text(fingerprint, FIFTH), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    settings = load_settings(configs)
    conn = connect(settings.db_file)
    for document, _, _ in FIFTH:
        add_document(conn, document, raw_key=document.doc_id)
    conn.commit()
    conn.close()
    for name in command.SCORE_MODELS.values():
        classifier_folder(settings, name).mkdir(parents=True)
    (classifier_folder(settings, "vector-both") / CHOICE_FILE).write_text(
        json.dumps({"plan": VECTOR_PLAN, "threshold": 0.5}), encoding="utf-8")
    write_llm_answers(settings, "2026-12-30", 5, [{document: LLM_TAGS[document] for document, _, _ in FIFTH}])
    return tmp_path / "repo"


def settings_of(repo):
    return load_settings(repo / "configs")


def answers_of(repo):
    return [item.answer for item in load_titled_answers(settings_of(repo), FINAL_ANSWERS).titled]


def signals_of(repo):
    settings = settings_of(repo)
    loaded = load_titled_answers(settings, FINAL_ANSWERS)
    llm_tags = command.stored_llm_tags(settings, 5, loaded.tag_set, [a.doc_id for a in answers_of(repo)])[1]
    return command.title_signals(settings, loaded, Opener(), llm_tags)


def record_of(repo) -> dict:
    return json.loads((repo / "results" / "2026-12-30-tag-designs" / "measure.json").read_text(encoding="utf-8"))


def saved_results(repo) -> list[Path]:
    return sorted(repo.glob("results/*-tag-designs/measure.json"))


def counts(hit: int, missed: int, wrong: int) -> Counts:
    return Counts(hit=hit, missed=missed, wrong=wrong)


def as_counts(record: dict) -> Counts:
    return counts(record["hit"], record["missed"], record["wrong"])


# ── 재기 전에 정해 둔 것 ──────────────────────────────────────────────────────

def test_what_is_measured_was_fixed_before_measuring():
    assert CHOSEN == TagDesign(MEAN, 0.2)
    assert REFERENCES == (TagDesign(NGRAM, 0.1), TagDesign(VECTOR, 0.5))
    assert FINAL_ANSWERS == (5,)
    assert (command.CLEAR_RECALL, command.CLEAR_PRECISION) == (0.93, 0.83)
    assert (command.LOW_RECALL, command.LOW_PRECISION) == (0.87, 0.77)


# ── 판정 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("seen, verdict", [
    (counts(93, 7, 0), OVER),            # 재현율 0.93, 정밀도 1
    (counts(83, 0, 17), OVER),           # 재현율 1, 정밀도 0.83
    (counts(92, 8, 0), NEAR),            # 재현율 0.92: 선은 넘었지만 0.03 안쪽
    (counts(82, 0, 18), NEAR),           # 정밀도 0.82: 선은 넘었지만 0.03 안쪽
    (counts(87, 13, 0), NEAR),           # 재현율 0.87: 선에 못 미치지만 0.03 안쪽
    (counts(77, 0, 23), NEAR),           # 정밀도 0.77
    (counts(86, 14, 0), UNDER),          # 재현율 0.86
    (counts(76, 0, 24), UNDER),          # 정밀도 0.76
    (counts(99, 1, 31), UNDER),          # 재현율은 높아도 정밀도 0.76이면 못 넘음
    (counts(86, 14, 17), UNDER),         # 정밀도는 선 언저리여도 재현율이 낮으면 못 넘음
])
def test_verdict_has_three_bands_around_the_line(seen, verdict):
    assert verdict_of(seen) == verdict


def test_verdict_is_under_when_a_share_cannot_be_worked_out():
    assert verdict_of(counts(0, 3, 0)) == UNDER       # 붙인 것이 없어 정밀도를 낼 수 없음
    assert verdict_of(counts(0, 0, 0)) == UNDER


def test_one_number_clear_of_the_line_is_not_enough_to_be_over():
    assert verdict_of(counts(93, 7, 20)) == NEAR      # 재현율 0.93, 정밀도 0.823
    assert verdict_of(counts(92, 8, 17)) == NEAR      # 재현율 0.92, 정밀도 0.844


# ── 세기 ──────────────────────────────────────────────────────────────────────

def test_the_chosen_design_is_counted_as_worked_out_by_hand(repo):
    measured = measure_design(CHOSEN, answers_of(repo), signals_of(repo))
    assert measured.counts == counts(4, 1, 1)
    assert (measured.name, measured.design) == ("mean@0.2", CHOSEN)
    assert "두 모델의 점수 평균" in measured.shown_as and "0.2" in measured.shown_as
    assert dict(measured.by_tag) == {"반도체": counts(1, 0, 0), "조선": counts(1, 0, 0), "우주항공": counts(0, 1, 0),
                                     "금융": counts(1, 0, 1), "방산": counts(1, 0, 0)}
    assert (measured.score.titles, measured.score.titles_to_find) == (6, 5)
    assert (measured.score.titles_missed, measured.score.titles_wrong) == (1, 1)


def test_references_are_the_llm_method_the_word_rules_and_each_model_alone(repo):
    answers, signals = answers_of(repo), signals_of(repo)
    llm, words, ngram, vector = measure_references(answers, signals)
    assert [one.name for one in (llm, words, ngram, vector)] == ["llm", "words", "ngram@0.1", "vector@0.5"]
    assert (llm.counts, ngram.counts, vector.counts) == (counts(5, 0, 0), counts(3, 2, 1), counts(2, 3, 0))
    assert (llm.design, words.design, ngram.design, vector.design) == (None, None, *REFERENCES)
    assert llm.tags_by_doc[CHIP.doc_id] == frozenset({Tag("반도체")})      # 세부 태그는 떼고 상위 태그만 본다


def test_word_rules_are_measured_from_the_words_named_in_each_title(repo):
    tag_set = load_tags(settings_of(repo).tags_file)
    words = measure_references(answers_of(repo), signals_of(repo))[1]
    assert words.tags_by_doc == {document.doc_id: upper_only(tag_set.tags_named_in(document.title))
                                 for document, _, _ in FIFTH}
    assert {tag.upper for tag in words.tags_by_doc[CHIP.doc_id]} == {"반도체"}     # 제목에 낱말이 있다
    assert words.tags_by_doc[BANK.doc_id] == frozenset()                           # 제목에 낱말이 없다


# ── 한 바퀴 ───────────────────────────────────────────────────────────────────

def test_run_saves_the_result_and_shows_the_verdict(repo, capsys):
    assert run_measuring(settings_of(repo), Opener(), now=lambda: NOW) == MEASURED
    out = capsys.readouterr().out
    assert "tag_answers_5.toml: 제목 6개, 꼭 붙어야 하는 상위 태그 5개" in out
    assert "두 모델의 점수 평균 (기준값 0.2): 정밀도 0.80, 재현율 0.80" in out and "(맞음 4, 놓침 1, 틀림 1)" in out
    assert "금융: 맞음 1, 놓침 0, 틀림 1" in out and "우주항공: 맞음 0, 놓침 1, 틀림 0" in out
    lines = out.splitlines()
    llm_line = next(place for place, line in enumerate(lines) if "(견줌) 방식 F:" in line)
    assert "정밀도 1.00, 재현율 1.00" in lines[llm_line] and lines[llm_line].endswith("→ 넘음")
    assert "둘 다 맞힘 4, 고른 설계만 0, 이 방식만 1, 둘 다 놓침 0" in lines[llm_line + 1]
    ngram_line = next(place for place, line in enumerate(lines) if "(견줌) 글자 조각 모델만 (기준값 0.1)" in line)
    assert "(맞음 3, 놓침 2, 틀림 1)" in lines[ngram_line] and lines[ngram_line].endswith("→ 못 넘음")
    assert "둘 다 맞힘 3, 고른 설계만 1, 이 방식만 0, 둘 다 놓침 1" in lines[ngram_line + 1]
    assert "(견줌) 문장 벡터 모델만 (기준값 0.5)" in out
    assert "판정: 못 넘음" in out
    assert "결과를 적은 곳: results/2026-12-30-tag-designs/measure.json" in out


def test_saved_record_holds_the_counts_the_verdict_and_what_it_was_measured_with(repo):
    run_measuring(settings_of(repo), Opener(), now=lambda: NOW)
    record = record_of(repo)
    chosen = record["chosen"]
    assert (as_counts(chosen["upper"]), chosen["verdict"], chosen["passes_line"]) == (counts(4, 1, 1), UNDER, False)
    assert chosen["design"] == {"kind": MEAN, "threshold": 0.2, "unsure_from": None}
    assert (chosen["titles_to_find"], chosen["titles_missed"], chosen["titles_wrong"]) == (5, 1, 1)
    assert as_counts(chosen["by_tag"]["금융"]) == counts(1, 0, 1)
    assert chosen["tags"][SNACK.doc_id] == ["금융"] and chosen["tags"][ROCKET.doc_id] == []
    assert record["needed_uppers"] == 5
    conditions = record["conditions"]
    assert conditions["answers_files"] == ["tag_answers_5.toml"] and conditions["titles"] == 6
    assert conditions["chosen"] == chosen["design"]
    assert [one["kind"] for one in conditions["references"]] == [NGRAM, VECTOR]
    assert conditions["score_models"] == {"ngram-both": None, "vector-both": VECTOR_PLAN}
    assert conditions["llm_answers_file"] == "2026-12-30-tag-methods/answers5-qwen3-8b-p1-F.json"
    assert conditions["lines"] == {"recall": 0.9, "precision": 0.8}
    assert conditions["clear"] == {"recall": 0.93, "precision": 0.83}
    assert conditions["low"] == {"recall": 0.87, "precision": 0.77}
    assert conditions["measured_at"].startswith("2026-12-30T03:00")


def test_saved_references_are_paired_with_the_chosen_design(repo):
    run_measuring(settings_of(repo), Opener(), now=lambda: NOW)
    llm, words, ngram, vector = record_of(repo)["references"]
    assert [one["name"] for one in (llm, words, ngram, vector)] == ["llm", "words", "ngram@0.1", "vector@0.5"]
    assert llm["paired_with_chosen"] == {"both": 4, "only_chosen": 0, "only_this": 1, "neither": 0}
    assert (llm["verdict"], llm["passes_line"], ngram["verdict"], ngram["passes_line"]) == (OVER, True, UNDER, False)
    assert (ngram["titles_to_find"], ngram["titles_missed"], ngram["titles_wrong"]) == (5, 2, 1)
    assert ngram["paired_with_chosen"] == {"both": 3, "only_chosen": 1, "only_this": 0, "neither": 1}
    assert vector["paired_with_chosen"] == {"both": 2, "only_chosen": 2, "only_this": 0, "neither": 1}
    assert (as_counts(ngram["upper"]), as_counts(vector["upper"])) == (counts(3, 2, 1), counts(2, 3, 0))
    assert llm["tags"][CHIP.doc_id] == ["반도체"]            # 상위 태그만 적는다
    assert (llm["design"], ngram["design"]["threshold"]) == (None, 0.1)


def test_saved_record_has_no_titles(repo):
    run_measuring(settings_of(repo), Opener(), now=lambda: NOW)
    text = (repo / "results" / "2026-12-30-tag-designs" / "measure.json").read_text(encoding="utf-8")
    assert not [document.title for document, _, _ in FIFTH if document.title in text]


def test_both_models_are_read_from_the_folders_trained_on_both_kinds_of_labels(repo):
    opener = Opener()
    run_measuring(settings_of(repo), opener, now=lambda: NOW)
    assert opener.loaded == [("ngram", "ngram-both"), ("vector", "vector-both")]


# ── 한 번만 잰다 ──────────────────────────────────────────────────────────────

def test_a_second_run_is_refused_and_the_first_result_is_kept(repo, monkeypatch, capsys):
    monkeypatch.setattr(command, "open_trainer", Opener())
    assert command.main([]) == MEASURED
    kept = [path.read_text(encoding="utf-8") for path in saved_results(repo)]
    assert len(kept) == 1
    capsys.readouterr()
    opener = Opener()
    monkeypatch.setattr(command, "open_trainer", opener)
    assert command.main([]) == NOT_MEASURED
    out = capsys.readouterr().out
    assert "이미 잰 결과가 있습니다" in out and "한 번만" in out
    assert opener.loaded == []                                    # 모델을 읽기도 전에 멈춘다
    assert [path.read_text(encoding="utf-8") for path in saved_results(repo)] == kept


def test_a_result_of_another_day_also_counts_as_measured(repo):
    old = repo / "results" / "2026-12-01-tag-designs" / "measure.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}", encoding="utf-8")
    with pytest.raises(command.AlreadyMeasured, match="2026-12-01-tag-designs/measure.json"):
        run_measuring(settings_of(repo), Opener(), now=lambda: NOW)


def test_the_choosing_result_in_the_same_folder_does_not_count_as_measured(repo):
    chosen = repo / "results" / "2026-12-30-tag-designs" / "choose.json"
    chosen.parent.mkdir(parents=True)
    chosen.write_text("{}", encoding="utf-8")
    assert run_measuring(settings_of(repo), Opener(), now=lambda: NOW) == MEASURED


def test_there_is_no_way_to_measure_without_saving(repo, monkeypatch, capsys):
    opener = Opener()
    monkeypatch.setattr(command, "open_trainer", opener)
    with pytest.raises(SystemExit) as stopped:
        command.main(["--no-save"])
    assert stopped.value.code == NOT_MEASURED
    assert "--no-save" in capsys.readouterr().err
    assert opener.loaded == [] and not saved_results(repo)


# ── 잴 수 없을 때 ─────────────────────────────────────────────────────────────

def test_without_the_stored_llm_answers_the_command_says_what_to_run_first(repo, monkeypatch, capsys):
    shutil.rmtree(repo / "results")
    monkeypatch.setattr(command, "open_trainer", Opener())
    assert command.main([]) == NOT_MEASURED
    out = capsys.readouterr().out
    assert "잴 수 없음" in out and "compare_tag_methods --answers 5 --methods F" in out
    assert not saved_results(repo)


def test_without_a_kept_model_the_command_says_to_train_first(repo, monkeypatch, capsys):
    shutil.rmtree(classifier_folder(settings_of(repo), "vector-both"))
    monkeypatch.setattr(command, "open_trainer", Opener())
    assert command.main([]) == NOT_MEASURED
    assert "train_tag_classifier train --features vector" in capsys.readouterr().out
    assert not saved_results(repo)


def test_a_title_missing_from_the_db_stops_the_measuring(repo, monkeypatch, capsys):
    settings = settings_of(repo)
    conn = connect(settings.db_file)
    conn.execute("DELETE FROM document WHERE doc_id = ?", (ARMS.doc_id,))
    conn.commit()
    conn.close()
    monkeypatch.setattr(command, "open_trainer", Opener())
    assert command.main([]) == NOT_MEASURED
    assert "제목이 이 DB에" in capsys.readouterr().out
    assert not saved_results(repo)
