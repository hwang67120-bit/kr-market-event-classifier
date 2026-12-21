import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from fake_naver import CLIENT_ID, CLIENT_SECRET, SEOUL, FakeNaver, article, articles_from
from kmec.collect.http import HttpError, RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.news import NaverNewsClient
from kmec.domain.settings import MissingSecret, load_settings
from kmec.domain.stocks import Stock
from kmec.pipelines import collect as collect_pipeline
from kmec.pipelines.collect import (
    collect_news,
    news_requests_left,
    news_requests_used_today,
)
from kmec.store.db import connect
from kmec.store.raw_files import iter_raw, raw_days
from kmec.store.runs import last_run, start_run

REAL_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
D4, D5 = date(2026, 1, 4), date(2026, 1, 5)
NOON = datetime(2026, 1, 5, 12, 0, tzinfo=SEOUL)                # 1월 5일 한국 시간 낮 12시
NOW = datetime(2026, 1, 5, 4, 0, tzinfo=timezone.utc)           # 같은 날 한국 시간 13시
ALPHA, BETA = Stock("000001", "알파전자", "알파전자"), Stock("000002", "BETA홀딩스", "베타홀딩스")


@pytest.fixture
def repo(tmp_path):
    """실제 설정 파일을 복사해 만든 임시 저장소. 자료는 이 안에만 쌓인다."""
    shutil.copytree(REAL_CONFIGS, tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def conn(settings):
    connection = connect(settings.db_file)
    yield connection
    connection.close()


def make_client(fake, request_limit=100, page_size=100):
    return NaverNewsClient(CLIENT_ID, CLIENT_SECRET, throttle=Throttle(0),
                           budget=RequestBudget(request_limit), page_size=page_size,
                           fetch=fake, sleep=lambda seconds: None)


def newsroom():
    """알파전자: 5일 낮 12시부터 6시간마다 5건 (5일 3건, 4일 2건). 베타홀딩스: 5일 1건."""
    return FakeNaver({
        "알파전자": articles_from(NOON, 5, minutes_apart=360),
        "베타홀딩스": [article(21, NOON)],
    })


def stored_keys(settings, day):
    return [record.key for record in iter_raw(settings.raw_dir, "news", day)]


def settings_with_naver(repo, **values):
    """local.toml로 [naver]의 값을 바꾼 설정."""
    lines = "".join(f"{name} = {value}\n" for name, value in values.items())
    (repo / "configs" / "local.toml").write_text("[naver]\n" + lines, encoding="utf-8")
    return load_settings(repo / "configs")


# ── 받아서 저장하기 ───────────────────────────────────────────────────────────

def test_news_is_stored_by_the_day_it_came_out_and_the_run_is_recorded(settings, conn):
    counts = collect_news(settings, conn, make_client(newsroom()), [ALPHA, BETA], D4, D5, now=lambda: NOW)
    assert counts == {
        "stocks_done": 2, "requests": 2, "received": 6, "in_period": 6, "added": 6, "skipped": 0,
        "cut_short": [], "last_stock_done": "000002",
    }
    assert raw_days(settings.raw_dir, "news") == [D4, D5]
    assert stored_keys(settings, D5) == [
        "000001:https://news.example.invalid/read/1", "000001:https://news.example.invalid/read/2",
        "000001:https://news.example.invalid/read/3", "000002:https://news.example.invalid/read/21"]
    assert stored_keys(settings, D4) == [
        "000001:https://news.example.invalid/read/4", "000001:https://news.example.invalid/read/5"]

    run = last_run(conn, "collect_news")
    assert run["status"] == "ok" and run["counts"] == counts
    assert run["config"] == {"first": "2026-01-04", "last": "2026-01-05", "stocks": ["000001", "000002"],
                             "page_size": 100, "max_pages_per_stock": 10, "request_limit": 100}


def test_a_stored_article_has_the_stock_the_title_and_the_links_but_no_summary(settings, conn):
    collect_news(settings, conn, make_client(newsroom()), [BETA], D5, D5, now=lambda: NOW)
    (record,) = iter_raw(settings.raw_dir, "news", D5)
    assert record.payload == {
        "stock_code": "000002", "corp_name": "BETA홀딩스", "query": "베타홀딩스",
        "title": "시험 기사 21",
        "link": "https://news.example.invalid/read/21",
        "originallink": "https://press.example.invalid/articles/21",
        "published_at": "2026-01-05T12:00:00+09:00",
    }
    assert record.fetched_at == NOW


def test_each_stock_is_searched_by_its_query(settings, conn):
    fake = newsroom()
    collect_news(settings, conn, make_client(fake), [ALPHA, BETA], D5, D5, now=lambda: NOW)
    assert [call["query"] for call in fake.calls] == ["알파전자", "베타홀딩스"]


def test_articles_outside_the_period_are_not_stored(settings, conn):
    counts = collect_news(settings, conn, make_client(newsroom()), [ALPHA], D4, D4, now=lambda: NOW)
    assert raw_days(settings.raw_dir, "news") == [D4]            # 5일 기사는 종료일 뒤라서 쓰지 않는다
    assert (counts["received"], counts["in_period"], counts["added"]) == (5, 2, 2)


def test_the_file_of_a_day_follows_korean_time(settings, conn):
    just_after_midnight = datetime(2026, 1, 5, 0, 30, tzinfo=SEOUL).astimezone(timezone.utc)   # UTC로는 1월 4일
    fake = FakeNaver({"알파전자": [article(1, just_after_midnight)]})
    collect_news(settings, conn, make_client(fake), [ALPHA], D5, D5, now=lambda: NOW)
    assert raw_days(settings.raw_dir, "news") == [D5]


def test_running_again_adds_nothing(settings, conn):
    collect_news(settings, conn, make_client(newsroom()), [ALPHA, BETA], D4, D5, now=lambda: NOW)
    before = {day: list(iter_raw(settings.raw_dir, "news", day)) for day in (D4, D5)}
    again = collect_news(settings, conn, make_client(newsroom()), [ALPHA, BETA], D4, D5,
                         now=lambda: NOW + timedelta(hours=1))
    assert (again["received"], again["added"], again["skipped"]) == (6, 0, 6)
    assert {day: list(iter_raw(settings.raw_dir, "news", day)) for day in (D4, D5)} == before


def test_an_article_found_for_two_stocks_is_kept_once_per_stock(settings, conn):
    shared = article(9, NOON, title="알파전자·베타홀딩스 손잡았다")
    fake = FakeNaver({"알파전자": [shared], "베타홀딩스": [shared]})
    counts = collect_news(settings, conn, make_client(fake), [ALPHA, BETA], D5, D5, now=lambda: NOW)
    assert counts["added"] == 2
    assert stored_keys(settings, D5) == ["000001:https://news.example.invalid/read/9",
                                         "000002:https://news.example.invalid/read/9"]


def test_a_stock_with_more_news_than_the_page_limit_is_reported(repo, tmp_path):
    settings = settings_with_naver(repo, page_size=2, max_pages_per_stock=2)
    conn = connect(settings.db_file)
    fake = FakeNaver({"알파전자": articles_from(NOON, 9, minutes_apart=1), "베타홀딩스": [article(21, NOON)]})
    counts = collect_news(settings, conn, make_client(fake, page_size=2), [ALPHA, BETA], D5, D5,
                          now=lambda: NOW)
    assert counts["cut_short"] == ["000001"]           # 알파전자는 9건 중 4건만 받았다
    assert (counts["requests"], counts["added"]) == (3, 5)
    conn.close()


def test_a_backwards_period_is_refused_before_any_request(settings, conn):
    fake = newsroom()
    with pytest.raises(ValueError):
        collect_news(settings, conn, make_client(fake), [ALPHA], D5, D4, now=lambda: NOW)
    assert fake.calls == [] and last_run(conn, "collect_news") is None


def test_the_credentials_are_not_stored_anywhere(settings, conn):
    collect_news(settings, conn, make_client(newsroom()), [ALPHA, BETA], D4, D5, now=lambda: NOW)
    conn.close()
    for path in settings.data_dir.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert CLIENT_SECRET.encode() not in content and CLIENT_ID.encode() not in content, path


# ── 멈췄을 때 ─────────────────────────────────────────────────────────────────

def test_the_request_limit_stops_the_run_and_keeps_what_was_stored(settings, conn):
    fake = newsroom()
    with pytest.raises(RequestBudgetSpent):
        collect_news(settings, conn, make_client(fake, request_limit=1), [ALPHA, BETA], D4, D5, now=lambda: NOW)
    assert len(fake.calls) == 1                                  # 둘째 요청은 나가지 않았다
    assert len(stored_keys(settings, D5)) == 3                   # 첫 종목의 것은 남아 있다
    run = last_run(conn, "collect_news")
    assert run["status"] == "failed" and run["error"].startswith("RequestBudgetSpent")
    assert (run["counts"]["stocks_done"], run["counts"]["last_stock_done"]) == (1, "000001")
    assert (run["counts"]["requests"], run["counts"]["added"]) == (1, 5)


def test_a_failed_request_is_still_counted(settings, conn):
    fake = newsroom()
    fake.scripted = [HttpError("응답 코드 400", status=400)]
    with pytest.raises(HttpError):
        collect_news(settings, conn, make_client(fake), [ALPHA, BETA], D4, D5, now=lambda: NOW)
    run = last_run(conn, "collect_news")
    assert run["status"] == "failed" and run["counts"]["requests"] == 1
    assert run["counts"]["stocks_done"] == 0


# ── 하루에 보낼 수 있는 요청 수 ───────────────────────────────────────────────

def test_requests_sent_earlier_today_are_counted(settings, conn):
    collect_news(settings, conn, make_client(newsroom()), [ALPHA, BETA], D4, D5, now=lambda: NOW)          # 2번
    collect_news(settings, conn, make_client(newsroom()), [ALPHA], D4, D5, now=lambda: NOW)                # 1번
    assert news_requests_used_today(conn, NOW + timedelta(hours=1)) == 3


def test_requests_of_a_failed_run_are_counted(settings, conn):
    with pytest.raises(RequestBudgetSpent):
        collect_news(settings, conn, make_client(newsroom(), request_limit=1), [ALPHA, BETA], D4, D5,
                     now=lambda: NOW)
    assert news_requests_used_today(conn, NOW) == 1


def test_the_day_turns_over_at_korean_midnight(settings, conn):
    before_midnight = datetime(2026, 1, 5, 23, 50, tzinfo=SEOUL)
    after_midnight = datetime(2026, 1, 6, 0, 10, tzinfo=SEOUL)
    collect_news(settings, conn, make_client(newsroom()), [ALPHA, BETA], D4, D5, now=lambda: before_midnight)
    assert news_requests_used_today(conn, before_midnight) == 2
    assert news_requests_used_today(conn, after_midnight) == 0      # 날이 바뀌면 다시 0부터
    assert before_midnight.astimezone(timezone.utc).date() == after_midnight.astimezone(timezone.utc).date()


def test_a_run_that_never_finished_counts_as_having_used_its_whole_limit(settings, conn):
    """프로그램이 죽으면 몇 번 보냈는지 남지 않는다. 적게 세어 한도를 넘지 않도록 다 쓴 것으로 센다."""
    start_run(conn, "collect_news", NOW, config={"request_limit": 40})
    assert news_requests_used_today(conn, NOW) == 40


def test_other_kinds_of_runs_are_not_counted(settings, conn):
    start_run(conn, "collect_dart", NOW, config={"request_limit": 40, "max_requests": 2000})
    assert news_requests_used_today(conn, NOW) == 0


def test_a_run_gets_the_smaller_of_the_run_limit_and_what_is_left_today(repo):
    settings = settings_with_naver(repo, max_requests_per_run=5, max_requests_per_day=8)
    conn = connect(settings.db_file)
    assert news_requests_left(settings, conn, NOW) == 5              # 오늘 처음: 실행 한 번의 상한
    start_run(conn, "collect_news", NOW, config={"request_limit": 5})
    assert news_requests_left(settings, conn, NOW) == 3              # 8 - 5
    start_run(conn, "collect_news", NOW, config={"request_limit": 5})
    assert news_requests_left(settings, conn, NOW) == 0              # 넘게 썼어도 0보다 작아지지 않는다
    conn.close()


# ── 명령 ──────────────────────────────────────────────────────────────────────

ARGV = ["news", "--from", "2026-01-04", "--to", "2026-01-05"]
TWO_STOCKS = ('[[stocks]]\ncode = "000001"\nname = "알파전자"\n\n'
              '[[stocks]]\ncode = "000002"\nname = "BETA홀딩스"\nquery = "베타홀딩스"\n')


@pytest.fixture
def command(repo, monkeypatch):
    """명령을 돌릴 준비: 임시 저장소에서, 종목 둘, 가짜 네이버, 기다리지 않는 요청 간격."""
    monkeypatch.chdir(repo)
    for name in ("NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET", "KMEC_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    (repo / "configs" / "stocks.toml").write_text(TWO_STOCKS, encoding="utf-8")
    (repo / ".env").write_text(f"NAVER_CLIENT_ID={CLIENT_ID}\nNAVER_CLIENT_SECRET={CLIENT_SECRET}\n",
                               encoding="utf-8")
    fake = newsroom()
    monkeypatch.setattr(collect_pipeline, "Throttle", lambda seconds: Throttle(0))
    monkeypatch.setattr(
        collect_pipeline, "NaverNewsClient",
        lambda *credentials, **options: NaverNewsClient(*credentials, **options, fetch=fake,
                                                        sleep=lambda seconds: None),
    )
    return fake


def test_main_reads_the_credentials_from_the_env_file_and_collects(repo, command, capsys):
    assert collect_pipeline.main(ARGV) == 0
    assert command.headers[0] == {"X-NCP-APIGW-API-KEY-ID": CLIENT_ID, "X-NCP-APIGW-API-KEY": CLIENT_SECRET}
    assert [call["query"] for call in command.calls] == ["알파전자", "베타홀딩스"]   # 종목 목록 파일에서 온 검색어
    assert len(list(iter_raw(repo / "data" / "raw", "news"))) == 6
    printed = capsys.readouterr()
    assert "네이버 뉴스 2026-01-04 ~ 2026-01-05" in printed.out and "added=6" in printed.out
    assert CLIENT_SECRET not in printed.out + printed.err and CLIENT_ID not in printed.out + printed.err


def test_main_refuses_to_run_without_the_credentials(repo, command):
    (repo / ".env").write_text(f"NAVER_CLIENT_ID={CLIENT_ID}\n", encoding="utf-8")   # Secret이 없음
    with pytest.raises(MissingSecret):
        collect_pipeline.main(ARGV)
    assert command.calls == [] and not (repo / "data" / "raw").exists()


def test_main_stops_at_the_run_limit_and_says_so(repo, command, capsys):
    (repo / "configs" / "local.toml").write_text("[naver]\nmax_requests_per_run = 1\n", encoding="utf-8")
    assert collect_pipeline.main(ARGV) == 1
    assert len(command.calls) == 1
    printed = capsys.readouterr().out
    assert "[뉴스] 멈춤" in printed and "요청 수 상한(1)" in printed and "저장되어 있습니다" in printed
    assert len(list(iter_raw(repo / "data" / "raw", "news"))) == 5       # 첫 종목의 것은 남아 있다


def test_main_sends_nothing_once_the_day_limit_is_used_up(repo, command, capsys):
    (repo / "configs" / "local.toml").write_text(
        "[naver]\nmax_requests_per_run = 2\nmax_requests_per_day = 3\n", encoding="utf-8")
    assert collect_pipeline.main(ARGV) == 0          # 2번
    assert collect_pipeline.main(ARGV) == 1          # 1번 남아 한 종목만 받고 멈춘다
    assert len(command.calls) == 3
    capsys.readouterr()
    assert collect_pipeline.main(ARGV) == 1          # 오늘 치를 다 썼다
    assert len(command.calls) == 3                   # 요청이 더 나가지 않았다
    printed = capsys.readouterr().out
    assert "오늘 보낼 수 있는 요청 수(3)를 다 썼습니다" in printed


def test_the_news_client_is_built_from_the_settings(repo, monkeypatch):
    """요청 간격 같은 값은 설정에서 온다. 코드에 박아 둔 값으로 돌지 않는다 (기본값과 다른 값으로 본다)."""
    settings = settings_with_naver(repo, min_interval_seconds=2.5, page_size=40, timeout_seconds=12,
                                   attempts=2)
    monkeypatch.setenv("NAVER_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("NAVER_CLIENT_SECRET", CLIENT_SECRET)
    intervals = []

    def recording_throttle(seconds):
        intervals.append(seconds)
        return Throttle(0)

    monkeypatch.setattr(collect_pipeline, "Throttle", recording_throttle)
    client = collect_pipeline.make_news_client(settings, 7)
    assert intervals == [2.5]
    assert (client._page_size, client._timeout, client._attempts) == (40, 12, 2)
    assert (client.request_limit, client.requests_made) == (7, 0)
