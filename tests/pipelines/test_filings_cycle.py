"""공시 한 바퀴(수집 → 정제 → 규칙 라벨)의 시험."""
import os
import shutil
import subprocess
import sys
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from fake_dart import API_KEY, FakeDart, item
from kmec.collect.dart import DartClient
from kmec.collect.http import Throttle
from kmec.domain.settings import load_settings
from kmec.pipelines.filings_cycle import (
    COLLECT,
    DEMO,
    DONE,
    FAILED,
    LABEL_RULES,
    NORMALIZE,
    REAL,
    SKIPPED,
    STEPS,
    FilingsJob,
    all_done,
    plan_job,
    run_steps,
)
from kmec.store.db import connect, count_documents
from kmec.store.raw_files import raw_file
from kmec.store.runs import last_run

REPO_ROOT = Path(__file__).resolve().parents[2]
D1, D2 = date(2026, 1, 2), date(2026, 1, 3)
NOW = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 자료는 이 안에만 쌓이고, 인증키는 없다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


def statuses(outcomes):
    return [(outcome.step, outcome.status) for outcome in outcomes]


def real_job(settings, fake, first=D1, last=D1):
    """실제 자료용 한 바퀴. DART 대신 가짜 응답을 쓴다."""
    def make_client():
        return DartClient(API_KEY, throttle=Throttle(0), fetch=fake, sleep=lambda seconds: None)
    return FilingsJob(REAL, settings, first, last, make_client=make_client)


# ── 견본 자료로 한 바퀴 ───────────────────────────────────────────────────────

def test_demo_cycle_runs_every_step(settings):
    outcomes = run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    assert statuses(outcomes) == [(COLLECT, DONE), (NORMALIZE, DONE), (LABEL_RULES, DONE)]
    assert all_done(outcomes)
    assert [outcome.error for outcome in outcomes] == [None, None, None]


def test_demo_cycle_counts_add_up(settings):
    collect, normalize, label = run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    assert (collect.counts["received"], collect.counts["added"], collect.counts["skipped"]) == (40, 40, 0)
    check = normalize.counts["check"]
    assert (check["raw_keys"], check["documents"], check["excluded"]) == (40, 38, 2)
    assert check["raw_keys"] == check["documents"] + check["excluded"]
    assert label.counts["documents"] == check["documents"]
    assert sum(label.counts["by_category"].values()) == label.counts["documents"]
    assert label.counts["labeled_new"] == 38


def test_demo_cycle_twice_adds_nothing(settings):
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    collect, normalize, label = run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    assert (collect.counts["added"], collect.counts["skipped"]) == (0, 40)
    assert (normalize.counts["documents_new"], normalize.counts["documents_existing"]) == (0, 38)
    assert (label.counts["labeled_new"], label.counts["labeled_existing"]) == (0, 38)


def test_demo_data_stays_apart_from_real_data(settings):
    run_steps(plan_job(settings, DEMO), now=lambda: NOW)
    assert (settings.data_dir / "demo" / "kmec.db").is_file()
    assert (settings.data_dir / "demo" / "raw" / "dart").is_dir()
    assert not settings.db_file.exists()
    assert not settings.raw_dir.exists()


def test_demo_job_covers_the_days_in_the_demo_file(settings):
    job = plan_job(settings, DEMO)
    assert (job.dataset, job.first, job.last) == (DEMO, date(2026, 12, 7), date(2026, 12, 11))
    assert job.settings.data_dir == settings.data_dir / "demo"


@pytest.mark.parametrize("first, last", [(D1, D1), (D1, None), (None, D1)])
def test_demo_job_does_not_take_a_period(settings, first, last):
    with pytest.raises(ValueError, match="견본"):
        plan_job(settings, DEMO, first, last)


def test_unknown_dataset_is_rejected(settings):
    with pytest.raises(ValueError, match="자료 종류"):
        plan_job(settings, "sample")


# ── 단계 고르기 ───────────────────────────────────────────────────────────────

def test_one_step_can_run_alone(settings):
    job = plan_job(settings, DEMO)
    assert statuses(run_steps(job, [COLLECT], now=lambda: NOW)) == [(COLLECT, DONE)]
    with closing(connect(job.settings.db_file)) as conn:
        assert count_documents(conn, "dart") == 0        # 정제는 아직 돌지 않았다
    assert statuses(run_steps(job, [NORMALIZE], now=lambda: NOW)) == [(NORMALIZE, DONE)]
    with closing(connect(job.settings.db_file)) as conn:
        assert count_documents(conn, "dart") == 38


def test_steps_without_data_finish_with_zero(settings):
    normalize, label = run_steps(plan_job(settings, DEMO), [NORMALIZE, LABEL_RULES], now=lambda: NOW)
    assert (normalize.status, label.status) == (DONE, DONE)
    assert normalize.counts["check"]["raw_keys"] == 0
    assert label.counts["documents"] == 0


@pytest.mark.parametrize("steps", [
    [],
    ["predict"],
    [NORMALIZE, COLLECT],
    [COLLECT, COLLECT],
    [LABEL_RULES, NORMALIZE, COLLECT],
])
def test_steps_must_be_known_and_in_order(settings, steps):
    with pytest.raises(ValueError):
        run_steps(plan_job(settings, DEMO), steps)
    assert not (settings.data_dir / "demo").exists()     # 거부할 때는 아무것도 만들지 않는다


def test_unknown_step_is_named_in_the_error(settings):
    with pytest.raises(ValueError, match="모르는 단계.*predict"):
        run_steps(plan_job(settings, DEMO), ["predict"])


def test_steps_constant_lists_the_order():
    assert STEPS == (COLLECT, NORMALIZE, LABEL_RULES)


# ── 실제 자료 쪽 ──────────────────────────────────────────────────────────────

def test_real_cycle_uses_the_real_data_folder(settings):
    fake = FakeDart({(D1, "Y"): [item(D1, 1, "Y", "단일판매ㆍ공급계약체결"), item(D1, 2, "Y", "사업보고서")]})
    collect, normalize, label = run_steps(real_job(settings, fake), now=lambda: NOW)
    assert (collect.status, normalize.status, label.status) == (DONE, DONE, DONE)
    assert label.counts["by_category"]["contract"] == 1
    assert settings.db_file.is_file()
    assert not (settings.data_dir / "demo").exists()


def test_real_cycle_without_a_key_stops_at_collect(settings):
    outcomes = run_steps(plan_job(settings, REAL, D1, D1), now=lambda: NOW)
    assert statuses(outcomes) == [(COLLECT, FAILED), (NORMALIZE, SKIPPED), (LABEL_RULES, SKIPPED)]
    assert not all_done(outcomes)
    assert outcomes[0].error.startswith("MissingSecret: DART_API_KEY")
    assert [outcome.counts for outcome in outcomes] == [{}, {}, {}]


def test_collect_that_could_not_even_start_is_still_recorded(settings):
    """인증키가 없어 수집기를 만들지 못한 것도 실행 기록에 남는다. 화면이 나중에 다시 보여 준다."""
    run_steps(plan_job(settings, REAL, D1, D1), now=lambda: NOW)
    with closing(connect(settings.db_file)) as conn:
        stopped = last_run(conn, "collect_dart")
    assert (stopped["status"], stopped["config"]) == ("failed", {"stopped_before_start": True})
    assert stopped["error"].startswith("MissingSecret: DART_API_KEY")
    assert stopped["finished_at"] == "2026-01-06T00:00:00+00:00"


def test_real_collect_without_a_period_stops_with_a_reason(settings):
    outcomes = run_steps(plan_job(settings, REAL), now=lambda: NOW)
    assert statuses(outcomes)[0] == (COLLECT, FAILED)
    assert "기간" in outcomes[0].error


def test_real_steps_after_collect_need_no_key_and_no_period(settings):
    outcomes = run_steps(plan_job(settings, REAL), [NORMALIZE, LABEL_RULES], now=lambda: NOW)
    assert statuses(outcomes) == [(NORMALIZE, DONE), (LABEL_RULES, DONE)]


def test_refused_key_stops_the_cycle_without_showing_the_key(settings):
    fake = FakeDart()
    fake.scripted.append({"status": "010", "message": "등록되지 않은 키입니다."})
    outcomes = run_steps(real_job(settings, fake), now=lambda: NOW)
    assert statuses(outcomes) == [(COLLECT, FAILED), (NORMALIZE, SKIPPED), (LABEL_RULES, SKIPPED)]
    assert outcomes[0].error.startswith("DartAuthError")
    assert API_KEY not in outcomes[0].error
    with closing(connect(settings.db_file)) as conn:
        failed = last_run(conn, "collect_dart")
    assert failed["status"] == "failed"
    assert API_KEY not in failed["error"]


def test_a_step_that_stops_in_the_middle_skips_the_rest(settings):
    fake = FakeDart({(D1, "Y"): [item(D1, 1, "Y")]})
    job = real_job(settings, fake)
    run_steps(job, [COLLECT], now=lambda: NOW)
    with open(raw_file(settings.raw_dir, "dart", D1), "a", encoding="utf-8") as handle:
        handle.write("깨진 줄\n")
    outcomes = run_steps(job, [NORMALIZE, LABEL_RULES], now=lambda: NOW)
    assert statuses(outcomes) == [(NORMALIZE, FAILED), (LABEL_RULES, SKIPPED)]
    assert outcomes[0].error.startswith("CorruptRawFile")


def test_long_errors_are_cut_short(settings):
    def make_client():
        raise RuntimeError("가" * 5000)
    outcomes = run_steps(FilingsJob(REAL, settings, D1, D1, make_client=make_client), [COLLECT])
    assert len(outcomes[0].error) == 500


# ── 명령 ──────────────────────────────────────────────────────────────────────

def run_command(repo, *args):
    env = {name: value for name, value in os.environ.items()
           if name not in ("KMEC_CONFIG_DIR", "DART_API_KEY")}
    env.update(PYTHONPATH=str(REPO_ROOT / "src"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "kmec.pipelines.filings_cycle", *args],
                          cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8",
                          timeout=120)


def test_command_runs_the_demo_cycle(repo):
    done = run_command(repo, "--demo")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "[한 바퀴] 자료: 견본 (2026-12-07 ~ 2026-12-11)",
        "[한 바퀴] 수집: 끝남 — 받은 것 40, 새로 쓴 것 40, 이미 있던 것 0",
        "[한 바퀴] 정제: 끝남 — 원본 40 = 문서 38 + 뺀 것 2",
        "[한 바퀴] 규칙 라벨: 끝남 — 공시 문서 38건, 새로 붙인 것 38, 이미 붙어 있던 것 0",
    ]


def test_command_run_again_reports_nothing_new(repo):
    run_command(repo, "--demo")
    again = run_command(repo, "--demo")
    assert again.returncode == 0, again.stderr
    assert again.stdout.splitlines()[1:] == [
        "[한 바퀴] 수집: 끝남 — 받은 것 40, 새로 쓴 것 0, 이미 있던 것 40",
        "[한 바퀴] 정제: 끝남 — 원본 40 = 문서 38 + 뺀 것 2",
        "[한 바퀴] 규칙 라벨: 끝남 — 공시 문서 38건, 새로 붙인 것 0, 이미 붙어 있던 것 38",
    ]


def test_command_without_a_key_reports_where_it_stopped(repo):
    done = run_command(repo, "--from", "2026-01-02", "--to", "2026-01-02")
    assert done.returncode == 1
    lines = done.stdout.splitlines()
    assert lines[0] == "[한 바퀴] 자료: 실제 (2026-01-02 ~ 2026-01-02)"
    assert lines[1].startswith("[한 바퀴] 수집: 멈춤 — MissingSecret: DART_API_KEY")
    assert lines[2:] == ["[한 바퀴] 정제: 건너뜀 (앞 단계가 멈춤)",
                         "[한 바퀴] 규칙 라벨: 건너뜀 (앞 단계가 멈춤)"]


@pytest.mark.parametrize("args", [
    [],
    ["--from", "2026-01-02"],
    ["--to", "2026-01-02"],
    ["--demo", "--from", "2026-01-02", "--to", "2026-01-02"],
    ["--demo", "--to", "2026-01-02"],
])
def test_command_needs_either_demo_or_a_whole_period(repo, args):
    done = run_command(repo, *args)
    assert done.returncode == 2
    assert not (repo / "data").exists()
