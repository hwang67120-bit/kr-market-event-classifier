"""화면에 보여 줄 현황을 읽는 코드의 시험."""
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from fake_dart import API_KEY
from kmec.domain.categories import load_categories
from kmec.domain.settings import load_settings
from kmec.pipelines.filings_cycle import DEMO, REAL, STEP_RUN_KINDS, STEPS, plan_job, run_steps
from kmec.serve.status import read_status
from kmec.store.db import connect
from kmec.store.runs import start_run

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def after_demo_cycle(settings):
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    return read_status(settings, DEMO)


# ── 아직 아무것도 없을 때 ─────────────────────────────────────────────────────

def test_empty_status(settings):
    status = read_status(settings, DEMO)
    assert (status["dataset"], status["dataset_name"], status["labeler"]) == ("demo", "견본", "rule:v1")
    assert status["has_api_key"] is False
    assert status["counts"] == {"raw": 0, "documents": 0, "excluded": 0, "labels": 0}
    assert status["steps"] == [
        {"step": "collect", "name": "수집", "state": "never", "finished_at": None, "error": None},
        {"step": "normalize", "name": "정제", "state": "never", "finished_at": None, "error": None},
        {"step": "label_rules", "name": "규칙 라벨", "state": "never", "finished_at": None, "error": None},
    ]
    assert status["events"] == []


def test_empty_status_lists_every_category_with_zero(settings):
    categories = load_categories(settings.categories_file)
    by_category = read_status(settings, DEMO)["by_category"]
    assert [entry["key"] for entry in by_category] == list(categories.keys)
    assert {entry["count"] for entry in by_category} == {0}
    assert by_category[0] == {"key": "earnings", "name": "실적", "count": 0}


@pytest.mark.parametrize("dataset", [DEMO, REAL])
def test_reading_status_creates_no_file(settings, repo, dataset):
    read_status(settings, dataset)
    assert not (repo / "data").exists()


def test_unknown_dataset_is_rejected(settings):
    with pytest.raises(ValueError, match="자료 종류"):
        read_status(settings, "sample")


# ── 한 바퀴를 돌린 뒤 ─────────────────────────────────────────────────────────

def test_counts_after_a_demo_cycle(after_demo_cycle):
    assert after_demo_cycle["counts"] == {"raw": 40, "documents": 38, "excluded": 2, "labels": 38}


def test_steps_after_a_demo_cycle(after_demo_cycle):
    assert [(step["step"], step["state"], step["error"]) for step in after_demo_cycle["steps"]] == [
        ("collect", "done", None), ("normalize", "done", None), ("label_rules", "done", None)]
    assert {step["finished_at"] for step in after_demo_cycle["steps"]} == {"2026-01-06T00:00:00+00:00"}


def test_categories_after_a_demo_cycle(after_demo_cycle):
    counts = {entry["key"]: entry["count"] for entry in after_demo_cycle["by_category"]}
    assert counts == {"earnings": 4, "financing": 4, "contract": 5, "legal": 3, "mna": 3,
                      "shareholder_return": 5, "ownership": 5, "management": 3, "other": 6}


def test_events_are_listed_latest_day_first(after_demo_cycle):
    events = after_demo_cycle["events"]
    assert len(events) == 38
    days = [event["date"] for event in events]
    assert days == sorted(days, reverse=True)
    assert (days[0], days[-1]) == ("2026-12-11", "2026-12-07")


def test_an_event_shows_company_category_title_and_evidence(after_demo_cycle):
    by_title = {(event["date"], event["company"], event["title"]): event for event in after_demo_cycle["events"]}
    assert by_title[("2026-12-07", "다라화학", "주요사항보고서(유상증자결정)")] == {
        "date": "2026-12-07", "company": "다라화학", "stock_code": "DEMO02",
        "category": "financing", "category_name": "증자·감자·사채",
        "title": "주요사항보고서(유상증자결정)", "evidence": "유상증자",
    }
    unmatched = by_title[("2026-12-08", "카타물산", "주주총회소집결의")]
    assert (unmatched["category"], unmatched["category_name"], unmatched["evidence"]) == ("other", "기타", None)


def test_events_can_be_limited(settings, after_demo_cycle):
    limited = read_status(settings, DEMO, events_limit=5)
    assert limited["events"] == after_demo_cycle["events"][:5]
    assert limited["counts"]["labels"] == 38      # 건수는 줄지 않는다


def test_status_has_the_same_shape_before_and_after(settings):
    before = read_status(settings, DEMO)
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    after = read_status(settings, DEMO)
    assert before.keys() == after.keys()
    assert before["counts"].keys() == after["counts"].keys()
    assert [step.keys() for step in before["steps"]] == [step.keys() for step in after["steps"]]


def test_demo_and_real_are_reported_apart(settings, after_demo_cycle):
    real = read_status(settings, REAL)
    assert (real["dataset"], real["dataset_name"]) == ("real", "실제")
    assert real["counts"] == {"raw": 0, "documents": 0, "excluded": 0, "labels": 0}
    assert real["events"] == []


# ── 멈춘 단계, 실행 중인 단계 ─────────────────────────────────────────────────

def test_a_stopped_step_shows_its_error(settings):
    run_steps(plan_job(settings, REAL, date(2026, 1, 2), date(2026, 1, 2)), now=lambda: NOW)
    collect, normalize, label = read_status(settings, REAL)["steps"]
    assert (collect["state"], collect["finished_at"]) == ("failed", "2026-01-06T00:00:00+00:00")
    assert collect["error"].startswith("MissingSecret: DART_API_KEY")
    assert (normalize["state"], label["state"]) == ("never", "never")


def test_a_step_still_running_is_shown_as_running(settings):
    conn = connect(settings.db_file)
    start_run(conn, STEP_RUN_KINDS["normalize"], NOW, None, None)
    conn.close()
    states = {step["step"]: step["state"] for step in read_status(settings, REAL)["steps"]}
    assert states == {"collect": "never", "normalize": "running", "label_rules": "never"}


def test_every_step_has_a_run_kind_that_the_cycle_really_uses(settings):
    """현황은 실행 기록의 종류 이름으로 단계를 찾는다. 이름이 어긋나면 "아직 안 돌림"으로 보인다."""
    assert set(STEP_RUN_KINDS) == set(STEPS)
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    assert [step["state"] for step in read_status(settings, DEMO)["steps"]] == ["done", "done", "done"]


# ── 인증키 ────────────────────────────────────────────────────────────────────

def test_key_is_reported_without_its_value(settings, monkeypatch):
    monkeypatch.setenv("DART_API_KEY", API_KEY)
    status = read_status(settings, REAL)
    assert status["has_api_key"] is True
    assert API_KEY not in json.dumps(status, ensure_ascii=False)
