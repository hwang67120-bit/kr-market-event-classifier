import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from fake_dart import API_KEY, FakeDart, item
from kmec.collect.checks import CountMismatch
from kmec.collect.dart import DartClient
from kmec.collect.http import Throttle
from kmec.domain.settings import load_settings
from kmec.pipelines import normalize as normalize_pipeline
from kmec.pipelines.collect import collect_dart
from kmec.pipelines.normalize import normalize_source
from kmec.store.db import add_excluded, connect, count_documents
from kmec.store.raw_files import CorruptRawFile, append_raw, raw_file
from kmec.store.runs import last_run

REPO_ROOT = Path(__file__).resolve().parents[2]
D1, D2 = date(2026, 1, 2), date(2026, 1, 3)
NOW = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. 자료는 이 안에만 쌓인다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def conn(settings):
    connection = connect(settings.db_file)
    yield connection
    connection.close()


def collect_two_days(settings, conn):
    """가짜 DART에서 이틀 치를 받는다: 문서가 될 것 4건, 종목 코드가 없는 것 1건."""
    fake = FakeDart({
        (D1, "Y"): [item(D1, 1, "Y"), item(D1, 2, "Y"), {**item(D1, 3, "Y"), "stock_code": ""}],
        (D1, "K"): [item(D1, 11, "K")],
        (D2, "Y"): [{**item(D2, 21, "Y"), "stock_code": "000001", "corp_name": "시험회사1"}],
    })
    client = DartClient(API_KEY, throttle=Throttle(0), fetch=fake, sleep=lambda s: None)
    collect_dart(settings, conn, client, D1, D2, now=lambda: NOW)


def test_collect_then_normalize_end_to_end(settings, conn):
    collect_two_days(settings, conn)
    counts = normalize_source(settings, conn, "dart", now=lambda: NOW)
    assert counts["documents_new"] == 4 and counts["excluded_new"] == 1
    assert counts["raw"] == {
        "records": 5, "keys": 5, "later_versions": 0, "days": 2,
        "first_day": "2026-01-02", "last_day": "2026-01-03",
        "blank": {"stock_code": 1, "corp_name": 0, "report_nm": 0}}
    assert counts["check"] == {"raw_keys": 5, "documents": 4, "excluded": 1,
                               "excluded_by_reason": {"no_stock_code": 1}}
    run = last_run(conn, "normalize_dart")
    assert run["status"] == "ok" and run["counts"] == counts


def test_a_mismatch_fails_the_run(settings, conn):
    collect_two_days(settings, conn)
    normalize_source(settings, conn, "dart", now=lambda: NOW)
    conn.execute("DELETE FROM document WHERE doc_id = 'dart:20260102000011'")
    # 사라진 문서는 다음 정제에서 다시 만들어진다. 그래서 정제로는 되살릴 수 없는 어긋남을 만든다:
    # 원본에 없는 기록을 뺀 목록에 넣는다.
    conn.execute("INSERT INTO excluded VALUES ('dart', '20260109000099', 'empty_title', '')")
    with pytest.raises(CountMismatch):
        normalize_source(settings, conn, "dart", now=lambda: NOW)
    run = last_run(conn, "normalize_dart")
    assert run["status"] == "failed" and run["error"].startswith("CountMismatch")
    assert run["counts"]["documents_new"] == 1   # 어디까지 했는지는 남는다


def test_a_vanished_document_is_rebuilt_by_the_next_run(settings, conn):
    collect_two_days(settings, conn)
    normalize_source(settings, conn, "dart", now=lambda: NOW)
    conn.execute("DELETE FROM document WHERE doc_id = 'dart:20260102000011'")
    counts = normalize_source(settings, conn, "dart", now=lambda: NOW)
    assert counts["documents_new"] == 1 and count_documents(conn, "dart") == 4


def test_main_prints_a_report_with_the_stock_table(repo, settings, conn, capsys):
    collect_two_days(settings, conn)
    conn.close()
    assert normalize_pipeline.main(["dart", "--stocks", "000001, 000011,000099"]) == 0
    out = capsys.readouterr().out
    assert "원본: 5줄, 키 5개, 2일 (2026-01-02 ~ 2026-01-03)" in out
    assert "stock_code=1" in out
    assert "검사 통과: 원본 5 = 문서 4 + 뺀 것 1" in out
    assert "뺀 사유 no_stock_code: 1" in out
    assert "000001 시험회사1: 2" in out          # 이틀에 걸쳐 2건
    assert "000011 시험회사11: 1" in out
    assert "000099 (문서 없음): 0" in out        # 고른 종목에 문서가 없어도 줄은 나온다


def test_main_without_raw_data_reports_zero(repo, capsys):
    assert normalize_pipeline.main(["dart"]) == 0
    out = capsys.readouterr().out
    assert "검사 통과: 원본 0 = 문서 0 + 뺀 것 0" in out
    assert "0일 (- ~ -)" in out and "None" not in out


def test_main_stops_on_a_damaged_raw_file(repo, settings):
    append_raw(settings.raw_dir, "dart", D1, [("20260102000001", item(D1, 1))], NOW)
    with open(raw_file(settings.raw_dir, "dart", D1), "ab") as handle:
        handle.write('{"key": "끊긴 줄'.encode("utf-8"))
    with pytest.raises(CorruptRawFile):
        normalize_pipeline.main(["dart"])
    conn = connect(settings.db_file)
    assert last_run(conn, "normalize_dart")["status"] == "failed"
    assert count_documents(conn, "dart") == 0      # 깨진 날의 것은 하나도 들어가지 않았다
    conn.close()


NEWS_STOCKS = ('[[stocks]]\ncode = "000001"\nname = "시험자동차"\nquery = "시험차"\n'
               'aliases = ["시차"]\nlookalikes = ["시험차증권"]\n'
               '[[stocks]]\ncode = "000002"\nname = "시험전자"\n')     # 줄인 이름도 비슷한 다른 이름도 없는 종목


def news_raw(number, title):
    """수집이 뉴스 원본 파일에 쓰는 모양의 (키, 내용). 제목은 지어낸 것이다."""
    link = f"https://news.example.invalid/read/{number}"
    return f"000001:{link}", {
        "stock_code": "000001", "corp_name": "시험자동차", "query": "시험차", "title": title,
        "link": link, "originallink": link, "published_at": "2026-01-02T10:00:00+09:00"}


def test_news_is_normalized_and_counted_by_relation(repo, settings, conn, capsys):
    (repo / "configs" / "stocks.toml").write_text(NEWS_STOCKS, encoding="utf-8")
    append_raw(settings.raw_dir, "news", D1, [
        news_raw(1, "<b>시험차</b>, 신차 출시"), news_raw(2, "코스피 상승 마감"),
        news_raw(3, "시험차증권, 유상증자 결정"), news_raw(4, "시차, 공장 증설 결정")], NOW)
    counts = normalize_source(settings, conn, "news", now=lambda: NOW)
    # 제목에 회사 이름이 없어도 문서가 된다. 빼는 것이 없다.
    assert counts["check"] == {"raw_keys": 4, "documents": 4, "excluded": 0, "excluded_by_reason": {}}
    assert counts["raw"]["blank"] == {"stock_code": 0, "corp_name": 0, "title": 0, "link": 0}
    # 종목 연관성은 종목 목록(줄인 이름 "시차", 비슷한 다른 이름 "시험차증권")으로 센다.
    assert counts["by_relation"] == {"direct": 2, "unknown": 2}
    assert last_run(conn, "normalize_news")["config"] == {
        "source": "news", "retired_reasons": ["no_company_name", "other_company_name"]}
    assert count_documents(conn, "dart") == 0
    conn.close()

    assert normalize_pipeline.main(["news", "--stocks", "000001"]) == 0
    out = capsys.readouterr().out
    assert "검사 통과: 원본 4 = 문서 4 + 뺀 것 0" in out
    assert "종목 연관성 직접 관련: 2" in out and "종목 연관성 종목 미확인: 2" in out
    assert "000001 시험자동차: 4" in out
    assert "빼 두었다가" not in out


def test_news_excluded_by_the_old_rule_is_moved_to_documents_and_reported(repo, settings, capsys):
    """그전 규칙으로 빼 둔 원본이 있는 DB에서 돌리면, 문서로 옮기고 몇 건인지 적는다."""
    (repo / "configs" / "stocks.toml").write_text(NEWS_STOCKS, encoding="utf-8")
    records = [news_raw(1, "시험차, 신차 출시"), news_raw(2, "코스피 상승 마감")]
    append_raw(settings.raw_dir, "news", D1, records, NOW)
    conn = connect(settings.db_file)
    add_excluded(conn, "news", records[1][0], "no_company_name")
    conn.close()

    assert normalize_pipeline.main(["news"]) == 0
    out = capsys.readouterr().out
    assert "그전 규칙으로 빼 두었다가 이번에 문서가 된 것: 1" in out
    assert "검사 통과: 원본 2 = 문서 2 + 뺀 것 0" in out
    conn = connect(settings.db_file)
    assert last_run(conn, "normalize_news")["counts"]["excluded_released"] == 1
    conn.close()


def test_the_filing_run_record_keeps_its_shape(settings, conn):
    collect_two_days(settings, conn)
    normalize_source(settings, conn, "dart", now=lambda: NOW)
    assert last_run(conn, "normalize_dart")["config"] == {
        "source": "dart", "retired_reasons": ["no_company_name", "other_company_name"]}
    assert "by_relation" not in last_run(conn, "normalize_dart")["counts"]     # 종목 연관성은 뉴스에만 있다


@pytest.mark.parametrize("argv", [[], ["prices"], ["dart", "--unknown"]])
def test_main_rejects_bad_arguments(repo, argv):
    with pytest.raises(SystemExit):
        normalize_pipeline.main(argv)


def test_the_documented_command_line_really_starts():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.normalize", "--help"],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "--stocks" in done.stdout
