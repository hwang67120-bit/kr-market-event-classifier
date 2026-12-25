import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from fake_dart import API_KEY, FakeDart, item
from kmec.collect.dart import DartClient, DartLimitExceeded
from kmec.collect.http import RequestBudget, RequestBudgetSpent, Throttle
from kmec.domain.settings import MissingSecret, load_settings
from kmec.pipelines import collect as collect_pipeline
from kmec.pipelines.collect import RequestBudgetExceeded, collect_dart, days_between
from kmec.store.db import connect
from kmec.store.raw_files import iter_raw, raw_days
from kmec.store.runs import last_run

REAL_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
D1, D2, D3 = date(2026, 1, 2), date(2026, 1, 3), date(2026, 1, 4)
NOW = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def repo(tmp_path):
    """실제 설정 파일을 복사해 만든 임시 저장소. 자료는 이 안에만 쌓인다."""
    shutil.copytree(REAL_CONFIGS, tmp_path / "repo" / "configs")
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def conn(settings):
    connection = connect(settings.db_file)
    yield connection
    connection.close()


def make_client(fake, page_count=100):
    return DartClient(API_KEY, throttle=Throttle(0), page_count=page_count, fetch=fake,
                      sleep=lambda seconds: None)


def filings(day, corp_cls, numbers):
    return [item(day, number, corp_cls) for number in numbers]


def market():
    return FakeDart({
        (D1, "Y"): filings(D1, "Y", range(1, 4)),       # 3건
        (D1, "K"): filings(D1, "K", range(11, 13)),     # 2건
        (D2, "Y"): filings(D2, "Y", range(21, 22)),     # 1건
        # D2의 코스닥, D3 전체는 공시 없음
    })


def test_days_between_includes_both_ends():
    assert days_between(D1, D3) == [D1, D2, D3]
    assert days_between(D1, D1) == [D1]
    with pytest.raises(ValueError):
        days_between(D2, D1)


def test_collect_writes_one_raw_file_per_day_and_records_the_run(settings, conn):
    counts = collect_dart(settings, conn, make_client(market()), D1, D3, now=lambda: NOW)
    assert counts["days_done"] == 3
    assert counts["received"] == counts["added"] == 6
    assert counts["skipped"] == 0
    assert counts["requests"] == 6            # 3일 x 2시장, 모두 한 쪽
    assert counts["last_day_done"] == "2026-01-04"

    assert raw_days(settings.raw_dir, "dart") == [D1, D2]   # 공시가 없던 날은 파일도 없다
    assert [r.key for r in iter_raw(settings.raw_dir, "dart", D1)] == [
        "20260102000001", "20260102000002", "20260102000003", "20260102000011", "20260102000012"]
    first = next(iter_raw(settings.raw_dir, "dart", D1))
    assert first.payload == item(D1, 1, "Y")   # 받은 그대로 저장
    assert first.fetched_at == NOW

    run = last_run(conn, "collect_dart")
    assert run["status"] == "ok" and run["counts"] == counts
    assert run["config"]["first"] == "2026-01-02" and run["config"]["last"] == "2026-01-04"
    assert run["config"]["corp_classes"] == ["Y", "K"]


def test_running_again_adds_nothing(settings, conn):
    collect_dart(settings, conn, make_client(market()), D1, D3, now=lambda: NOW)
    before = {day: list(iter_raw(settings.raw_dir, "dart", day)) for day in (D1, D2)}
    again = collect_dart(settings, conn, make_client(market()), D1, D3,
                         now=lambda: NOW + timedelta(days=1))
    assert (again["received"], again["added"], again["skipped"]) == (6, 0, 6)
    assert {day: list(iter_raw(settings.raw_dir, "dart", day)) for day in (D1, D2)} == before


def test_a_correction_arriving_later_is_appended(settings, conn):
    collect_dart(settings, conn, make_client(market()), D1, D1, now=lambda: NOW)
    changed = market()
    changed.filings[(D1, "Y")][0] = {**changed.filings[(D1, "Y")][0], "rm": "정"}
    later = collect_dart(settings, conn, make_client(changed), D1, D1,
                         now=lambda: NOW + timedelta(days=1))
    assert (later["added"], later["skipped"]) == (1, 4)
    versions = [r for r in iter_raw(settings.raw_dir, "dart", D1) if r.key == "20260102000001"]
    assert [v.payload["rm"] for v in versions] == ["", "정"]


def test_many_pages_are_all_stored(settings, conn):
    fake = FakeDart({(D1, "Y"): filings(D1, "Y", range(1, 251))})
    counts = collect_dart(settings, conn, make_client(fake, page_count=100), D1, D1, now=lambda: NOW)
    assert counts["added"] == 250
    assert counts["requests"] == 4            # 유가증권 3쪽 + 코스닥 1쪽(없음)
    assert len(list(iter_raw(settings.raw_dir, "dart", D1))) == 250


def test_failure_keeps_earlier_days_and_marks_the_run_failed(settings, conn):
    class FailsOnSecondDay(FakeDart):
        def __call__(self, url, params, timeout):
            if params["bgn_de"] == "20260103":
                self.calls.append(dict(params))
                return {"status": "020", "message": "요청 제한을 초과하였습니다."}
            return super().__call__(url, params, timeout)

    fake = FailsOnSecondDay(market().filings)
    with pytest.raises(DartLimitExceeded):
        collect_dart(settings, conn, make_client(fake), D1, D3, now=lambda: NOW)

    assert len(list(iter_raw(settings.raw_dir, "dart", D1))) == 5   # 첫날 것은 남아 있다
    run = last_run(conn, "collect_dart")
    assert run["status"] == "failed"
    assert run["error"].startswith("DartLimitExceeded")
    assert run["counts"]["days_done"] == 1
    assert run["counts"]["last_day_done"] == "2026-01-02"           # 어디까지 했는지
    assert run["counts"]["requests"] == 3                           # 실패한 요청도 센다
    assert run["counts"]["added"] == 5


def test_request_budget_stops_the_run(repo, tmp_path):
    (repo / "configs" / "local.toml").write_text("[dart]\nmax_requests_per_run = 3\n",
                                                 encoding="utf-8")
    settings = load_settings(repo / "configs")
    conn = connect(settings.db_file)
    client = make_client(market())
    with pytest.raises(RequestBudgetExceeded) as caught:
        collect_dart(settings, conn, client, D1, D3, now=lambda: NOW)
    assert client.requests_made == 3
    assert "2026-01-03" in str(caught.value)                        # 어디서부터 다시 할지 알려 준다
    run = last_run(conn, "collect_dart")
    assert run["status"] == "failed" and run["counts"]["days_done"] == 1
    conn.close()


def test_the_key_is_not_stored_anywhere(settings, conn):
    collect_dart(settings, conn, make_client(market()), D1, D3, now=lambda: NOW)
    conn.close()
    for path in settings.data_dir.rglob("*"):
        if path.is_file():
            assert API_KEY.encode() not in path.read_bytes(), path


def test_main_refuses_to_run_without_a_key(repo, monkeypatch):
    monkeypatch.chdir(repo)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    with pytest.raises(MissingSecret):
        collect_pipeline.main(["dart", "--from", "2026-01-02", "--to", "2026-01-02"])
    assert not (repo / "data" / "raw").exists()


def test_main_reads_the_key_from_the_env_file_and_collects(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    (repo / ".env").write_text(f"DART_API_KEY={API_KEY}\n", encoding="utf-8")
    fake = market()
    monkeypatch.setattr(collect_pipeline, "Throttle", lambda seconds: Throttle(0))
    monkeypatch.setattr(
        collect_pipeline, "DartClient",
        lambda key, **options: DartClient(key, **options, fetch=fake, sleep=lambda s: None),
    )
    assert collect_pipeline.main(["dart", "--from", "2026-01-02", "--to", "2026-01-03"]) == 0
    assert fake.calls[0]["crtfc_key"] == API_KEY
    assert len(list(iter_raw(repo / "data" / "raw", "dart"))) == 6
    printed = capsys.readouterr()
    assert "added=6" in printed.out
    assert API_KEY not in printed.out and API_KEY not in printed.err


@pytest.mark.parametrize("argv", [
    ["dart"],                                                # 기간 없음
    ["dart", "--from", "2026-01-02"],                        # 종료일 없음
    ["dart", "--from", "2026-13-01", "--to", "2026-01-02"],  # 없는 날짜
    ["dart", "--from", "1월 2일", "--to", "2026-01-02"],      # 날짜가 아님
    ["prices", "--from", "2026-01-02", "--to", "2026-01-02"],  # 아직 없는 출처
])
def test_main_rejects_bad_arguments(repo, monkeypatch, argv):
    monkeypatch.chdir(repo)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        collect_pipeline.main(argv)


def test_main_accepts_dates_without_dashes(repo, monkeypatch):
    """파이썬은 20260102 꼴도 날짜로 읽는다. 막지 않고 같은 날로 받아들인다."""
    monkeypatch.chdir(repo)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    (repo / ".env").write_text(f"DART_API_KEY={API_KEY}\n", encoding="utf-8")
    fake = market()
    monkeypatch.setattr(collect_pipeline, "Throttle", lambda seconds: Throttle(0))
    monkeypatch.setattr(
        collect_pipeline, "DartClient",
        lambda key, **options: DartClient(key, **options, fetch=fake, sleep=lambda s: None),
    )
    assert collect_pipeline.main(["dart", "--from", "20260102", "--to", "20260102"]) == 0
    assert {call["bgn_de"] for call in fake.calls} == {"20260102"}


def test_the_documented_command_line_really_starts():
    """명령으로 불렀을 때(python -m ...) 실제로 도는지 본다. 시험에서는 설치 없이 PYTHONPATH=src 로 부른다.

    함수를 직접 부르는 시험만으로는, 명령으로 실행했을 때 모듈을 못 찾는 문제를 잡지 못한다.
    """
    repo_root = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DART_API_KEY")}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.collect", "--help"],
                          cwd=repo_root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "--from" in done.stdout and "--to" in done.stdout


def test_dart_client_is_built_from_the_settings(repo, settings, monkeypatch):
    """요청 간격 같은 값은 설정에서 온다. 코드에 박아 둔 값으로 돌지 않는다."""
    monkeypatch.setenv("DART_API_KEY", API_KEY)
    intervals = []

    def recording_throttle(seconds):
        intervals.append(seconds)
        return Throttle(0)

    monkeypatch.setattr(collect_pipeline, "Throttle", recording_throttle)
    client = collect_pipeline.make_dart_client(settings)
    assert intervals == [settings.dart.min_interval_seconds] == [1.0]
    assert (client._page_count, client._timeout, client._attempts) == (100, 30, 3)


def test_a_dart_client_made_with_a_request_limit_keeps_it(settings, monkeypatch):
    """상한을 주어 만든 수집기는 상한에 닿으면 요청을 보내지 않는다. 상한이 0이면 한 번도 나가지 않는다."""
    monkeypatch.setenv("DART_API_KEY", API_KEY)
    client = collect_pipeline.make_dart_client(settings, RequestBudget(0))
    with pytest.raises(RequestBudgetSpent):
        client.fetch_recent(date(2026, 1, 2), date(2026, 1, 2))
    assert client.requests_made == 0
