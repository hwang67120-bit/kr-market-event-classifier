"""지수 보기 명령. 인터넷을 쓰지 않는다. 지수 자료는 가짜가 대신한다. 값은 모두 지어낸 것이다."""
import shutil
from datetime import date
from pathlib import Path

import pytest
from fake_market_index import SERVICE_KEY, FakeMarketIndex, index_day, refusal, weekdays

from kmec.collect.http import HttpError, RequestBudget, RequestBudgetSpent, Throttle
from kmec.collect.market_index import MarketIndexClient, MarketIndexKeyRefused
from kmec.domain.market_index import MONTH_AGO, WEEK_AGO, YEAR_AGO, summarize_index
from kmec.domain.settings import MissingSecret, load_settings
from kmec.pipelines import market_index as command
from kmec.pipelines.market_index import (
    DAYS_BACK,
    NOT_SHOWN,
    SHOWN,
    NoIndexDays,
    UnknownIndex,
    look_at_index,
    make_index_client,
    summary_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KOSPI, KOSDAQ = "코스피", "코스닥"
TODAY = date(2026, 12, 27)          # 일요일. 가장 새 거래일은 12월 25일(금)이다
YEAR_OF_DAYS = (weekdays(KOSPI, date(2025, 11, 3), date(2026, 12, 25), start="4000.00", step="2.50")
                + weekdays(KOSDAQ, date(2025, 11, 3), date(2026, 12, 25), start="700.00", step="0.10"))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DATA_GO_KR_SERVICE_KEY", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


def client_for(fake, budget=None) -> MarketIndexClient:
    return MarketIndexClient(SERVICE_KEY, throttle=Throttle(0), attempts=1, budget=budget, fetch=fake,
                             sleep=lambda seconds: None)


@pytest.fixture
def index_source(monkeypatch):
    """명령이 만드는 지수 수집기를 가짜 자료를 보는 것으로 바꾼다. 가짜 자료를 돌려준다."""
    fake = FakeMarketIndex(list(YEAR_OF_DAYS))
    made = []

    def make(settings, budget=None):
        made.append(budget)
        return client_for(fake, budget)

    monkeypatch.setattr(command, "make_index_client", make)
    fake.budgets = made
    return fake


# ── 지수 하나 보기 ────────────────────────────────────────────────────────────

def test_one_request_fetches_a_year_and_two_weeks_up_to_today(settings):
    fake = FakeMarketIndex(list(YEAR_OF_DAYS))
    summary = look_at_index(client_for(fake), settings, KOSPI, TODAY)
    assert DAYS_BACK == 380
    assert [(call["idxNm"], call["beginBasDt"], call["endBasDt"]) for call in fake.calls] == [
        (KOSPI, "20251212", "20261228")]
    assert summary.latest.day == date(2026, 12, 25) and summary.not_compared == ()
    assert summary == summarize_index([day for day in YEAR_OF_DAYS if day.name == KOSPI
                                       and day.day >= date(2025, 12, 12)])


def test_an_index_that_is_not_in_the_settings_is_not_asked_for(settings):
    fake = FakeMarketIndex(list(YEAR_OF_DAYS))
    with pytest.raises(UnknownIndex, match="코스피, 코스닥"):
        look_at_index(client_for(fake), settings, "나스닥", TODAY)
    assert fake.calls == []


def test_a_period_without_any_day_says_so(settings):
    with pytest.raises(NoIndexDays, match="2025-12-12~2026-12-27에 받은 값이 없습니다"):
        look_at_index(client_for(FakeMarketIndex()), settings, KOSPI, TODAY)


# ── 보여 주는 줄 ──────────────────────────────────────────────────────────────

def test_the_lines_show_the_close_the_comparisons_and_the_year_range():
    days = [index_day(KOSPI, date(2025, 12, 24), "4100.00", low="4000.00", high="4200.00"),
            index_day(KOSPI, date(2026, 11, 25), "5000.00"),
            index_day(KOSPI, date(2026, 12, 18), "5300.00", high="5400.00", low="5300.00"),
            index_day(KOSPI, date(2026, 12, 24), "5200.45"),
            index_day(KOSPI, date(2026, 12, 25), "5223.44", opening="5210.00", high="5250.50", low="5190.25",
                      volume=166544000, traded_value=10979400000000)]
    assert summary_lines(summarize_index(days), date(2026, 12, 25)) == [
        "코스피: 2026-12-25 종가 5,223.44",
        "  그날 시가 5,210.00, 고가 5,250.50, 저가 5,190.25, 거래량 166,544,000, 거래대금 10,979,400,000,000 "
        "(거래량과 거래대금은 자료가 준 수 그대로)",
        "  전 거래일(2026-12-24) 5,200.45보다 +22.99 (+0.44%)",
        "  한 주 전(2026-12-18) 5,300.00보다 -76.56 (-1.44%)",
        "  한 달 전(2026-11-25) 5,000.00보다 +223.44 (+4.47%)",
        "  1년 전(2025-12-24) 4,100.00보다 +1,123.44 (+27.40%)",
        "  최근 1년 범위(2026-11-25~2026-12-25): 최저 5,000.00 (2026-11-25), 최고 5,400.00 (2026-12-18). "
        "종가는 최저에서 최고까지의 56% 자리. 받은 자료가 1년에 못 미쳐 받은 만큼만 쟀습니다",
    ]


def test_the_first_line_says_when_the_newest_day_is_not_today():
    lines = summary_lines(summarize_index([index_day(KOSPI, date(2026, 12, 25), "5223.44")]), TODAY)
    assert lines[0] == "코스피: 2026-12-25 종가 5,223.44 (받은 것 가운데 가장 새 날입니다. 오늘은 2026-12-27)"


def test_what_could_not_be_compared_is_said_and_a_point_range_has_no_position():
    lines = summary_lines(summarize_index([index_day(KOSPI, date(2026, 12, 25), "5223.44")]), date(2026, 12, 25))
    assert lines[2:6] == [f"  {label}: 견줄 날의 값이 받은 자료에 없어 견주지 못했습니다"
                          for label in ("전 거래일", WEEK_AGO, MONTH_AGO, YEAR_AGO)]
    assert len(lines) == 7
    assert lines[6] == ("  최근 1년 범위(2026-12-25~2026-12-25): 최저 5,223.44 (2026-12-25), 최고 5,223.44 (2026-12-25)"
                        ". 받은 자료가 1년에 못 미쳐 받은 만큼만 쟀습니다")


def test_a_whole_year_range_does_not_say_it_is_short(settings):
    summary = look_at_index(client_for(FakeMarketIndex(list(YEAR_OF_DAYS))), settings, KOSPI, TODAY)
    lines = summary_lines(summary, TODAY)
    assert lines[-1].startswith("  최근 1년 범위(2025-12-26~2026-12-25): 최저 ") and "못 미쳐" not in lines[-1]
    assert lines[-1].endswith("종가는 최저에서 최고까지의 100% 자리")


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_the_command_shows_every_index_of_the_settings(repo, capsys, index_source):
    assert command.main(["--today", "2026-12-27"]) == SHOWN
    shown = capsys.readouterr().out.splitlines()
    # 2025-11-03(월)~2026-12-25(금)은 418일 = 59주와 닷새라 평일이 300일이다. 종가는 4000 + 299 × 2.5 = 4747.50
    assert shown[0] == "[지수] 코스피: 2026-12-25 종가 4,747.50 (받은 것 가운데 가장 새 날입니다. 오늘은 2026-12-27)"
    assert shown[1].startswith("[지수]   그날 시가 4,747.50, 고가 4,747.50, 저가 4,747.50, 거래량 1,000, 거래대금 5,000")
    assert shown[2] == "[지수]   전 거래일(2026-12-24) 4,745.00보다 +2.50 (+0.05%)"
    assert shown[7].startswith("[지수] 코스닥: 2026-12-25 종가 729.90")
    assert shown[-3].startswith("[지수] 출처: 공공데이터포털 금융위원회_지수시세정보") and "실시간이 아닙니다" in shown[-3]
    assert shown[-2] == ("[지수] 받은 값은 저장하지 않았습니다. 지난 값끼리 견준 것입니다. "
                         "앞으로 오를지 내릴지는 말하지 않습니다.")
    assert shown[-1] == "[지수] 요청 2번을 썼습니다."
    assert len(shown) == 17 and [call["idxNm"] for call in index_source.calls] == [KOSPI, KOSDAQ]


def test_the_command_shows_only_the_indexes_named(repo, capsys, index_source):
    assert command.main(["--today", "2026-12-27", KOSDAQ]) == SHOWN
    shown = capsys.readouterr().out
    assert "코스닥: 2026-12-25" in shown and "코스피" not in shown
    assert [call["idxNm"] for call in index_source.calls] == [KOSDAQ]


def test_the_command_stores_nothing(repo, capsys, index_source):
    command.main(["--today", "2026-12-27"])
    assert not (repo / "data").exists()


def test_the_command_uses_today_in_korea_when_no_day_is_given(repo, capsys, index_source, monkeypatch):
    monkeypatch.setattr(command, "today_in_korea", lambda: date(2026, 12, 21))
    command.main([KOSPI])
    assert index_source.calls[0]["endBasDt"] == "20261222"
    assert "코스피: 2026-12-21 종가" in capsys.readouterr().out


def test_the_command_limits_its_requests_by_the_settings(repo, capsys, index_source):
    (repo / "configs" / "local.toml").write_text("[market_index]\nmax_requests = 1\n", encoding="utf-8")
    assert command.main(["--today", "2026-12-27"]) == NOT_SHOWN
    shown = capsys.readouterr().out
    assert [budget.limit for budget in index_source.budgets] == [1]
    assert "[지수] 코스닥: 보여 주지 못함: RequestBudgetSpent" in shown and "코스피: 2026-12-25" in shown
    assert shown.splitlines()[-1] == "[지수] 요청 1번을 썼습니다." and len(index_source.calls) == 1


def test_once_the_request_limit_is_spent_no_further_index_is_tried(repo, capsys, index_source):
    (repo / "configs" / "local.toml").write_text("[market_index]\nmax_requests = 1\n", encoding="utf-8")
    assert command.main(["--today", "2026-12-27", KOSPI, KOSDAQ, KOSPI]) == NOT_SHOWN
    shown = capsys.readouterr().out
    assert shown.count("보여 주지 못함") == 1 and len(index_source.calls) == 1


def test_the_day_given_with_today_is_used_and_not_the_real_today(repo, capsys, index_source, monkeypatch):
    """시험을 돌리는 날이 우연히 --today 와 같아도 통과하지 않게, 진짜 오늘을 다른 날로 바꿔 둔다."""
    monkeypatch.setattr(command, "today_in_korea", lambda: date(2026, 3, 3))
    assert command.main(["--today", "2026-06-10", KOSPI]) == SHOWN
    assert index_source.calls[0]["endBasDt"] == "20260611"
    assert capsys.readouterr().out.startswith("[지수] 코스피: 2026-06-10 종가")


def test_an_unknown_index_is_said_and_the_others_are_still_shown(repo, capsys, index_source):
    assert command.main(["--today", "2026-12-27", "나스닥", KOSPI]) == NOT_SHOWN
    shown = capsys.readouterr().out
    assert "[지수] 나스닥: 보여 주지 못함: UnknownIndex: 볼 수 있는 지수는 코스피, 코스닥입니다" in shown
    assert "코스피: 2026-12-25" in shown and len(index_source.calls) == 1


def test_a_refused_key_stops_the_command_without_asking_for_the_next_index(repo, capsys, index_source):
    index_source.scripted = [refusal("30")]
    assert command.main(["--today", "2026-12-27"]) == NOT_SHOWN
    shown = capsys.readouterr().out.splitlines()
    assert shown[0].startswith("[지수] 코스피: 보여 주지 못함: MarketIndexKeyRefused: ") and "활용신청" in shown[0]
    assert shown[1:] == ["[지수] 요청 1번을 썼습니다."]            # 보여 준 것이 없으면 출처 줄도 없다
    assert len(index_source.calls) == 1


def test_a_failure_of_one_index_does_not_stop_the_next(repo, capsys, index_source):
    index_source.scripted = [HttpError("응답 코드 404", status=404)]
    assert command.main(["--today", "2026-12-27"]) == NOT_SHOWN
    shown = capsys.readouterr().out
    assert "[지수] 코스피: 보여 주지 못함: HttpError: 응답 코드 404" in shown and "코스닥: 2026-12-25" in shown
    assert len(index_source.calls) == 2


def test_an_index_without_days_is_said(repo, capsys, index_source):
    index_source.days = [day for day in YEAR_OF_DAYS if day.name == KOSDAQ]
    assert command.main(["--today", "2026-12-27"]) == NOT_SHOWN
    assert "[지수] 코스피: 보여 주지 못함: NoIndexDays: 코스피: 2025-12-12~2026-12-27" in capsys.readouterr().out


def test_without_the_key_the_command_says_which_name_is_missing_and_asks_nothing(repo, capsys):
    assert command.main([]) == NOT_SHOWN
    shown = capsys.readouterr().out
    assert shown.startswith("[지수] 실행할 수 없음: MissingSecret: DATA_GO_KR_SERVICE_KEY") and shown.count("\n") == 1


def test_broken_settings_stop_the_command(repo, capsys):
    (repo / "configs" / "local.toml").write_text("[market_index]\nnames = []\n", encoding="utf-8")
    assert command.main([]) == NOT_SHOWN
    assert "[지수] 실행할 수 없음: InvalidSettings: market_index.names" in capsys.readouterr().out


# ── 수집기 만들기 ─────────────────────────────────────────────────────────────

def test_the_client_is_made_from_the_key_and_the_settings(settings, monkeypatch):
    monkeypatch.setenv("DATA_GO_KR_SERVICE_KEY", SERVICE_KEY)
    budget = RequestBudget(1)
    client = make_index_client(settings, budget)
    fake = FakeMarketIndex(list(YEAR_OF_DAYS))
    client._fetch = fake                                   # 인터넷에 묻지 않게 바꾼다
    client.fetch_days(KOSPI, date(2026, 12, 21), date(2026, 12, 25))
    assert fake.calls[0]["serviceKey"] == SERVICE_KEY and budget.spent == 1
    with pytest.raises(RequestBudgetSpent):
        client.fetch_days(KOSPI, date(2026, 12, 21), date(2026, 12, 25))


def test_the_client_reads_the_key_from_the_env_file_too(settings, repo):
    (repo / ".env").write_text(f"DATA_GO_KR_SERVICE_KEY={SERVICE_KEY}\n", encoding="utf-8")
    client = make_index_client(settings)
    fake = FakeMarketIndex()
    client._fetch = fake
    client.fetch_days(KOSPI, date(2026, 12, 21), date(2026, 12, 25))
    assert fake.calls[0]["serviceKey"] == SERVICE_KEY


def test_without_the_key_no_client_is_made(settings):
    with pytest.raises(MissingSecret, match="DATA_GO_KR_SERVICE_KEY"):
        make_index_client(settings)


def test_the_client_takes_its_interval_timeout_and_attempts_from_the_settings(repo, monkeypatch):
    monkeypatch.setenv("DATA_GO_KR_SERVICE_KEY", SERVICE_KEY)
    (repo / "configs" / "local.toml").write_text(
        "[market_index]\nmin_interval_seconds = 7.5\ntimeout_seconds = 11\nattempts = 2\n", encoding="utf-8")
    client = make_index_client(load_settings(repo / "configs"))
    seen = []

    def failing(url, params, timeout):
        seen.append(timeout)
        raise HttpError("연결 실패", retryable=True)

    client._fetch, client._sleep = failing, lambda seconds: None
    client._throttle._sleep = lambda seconds: seen.append(("기다림", round(seconds, 1)))
    with pytest.raises(HttpError):
        client.fetch_days(KOSPI, date(2026, 12, 21), date(2026, 12, 25))
    assert [one for one in seen if not isinstance(one, tuple)] == [11, 11]           # 두 번만, 11초 제한으로
    assert [one for one in seen if isinstance(one, tuple)] == [("기다림", 7.5)]      # 둘째 요청 앞에서 7.5초


def test_a_refused_key_is_an_error_of_its_own_kind(settings):
    fake = FakeMarketIndex()
    fake.scripted = [refusal("30")]
    with pytest.raises(MarketIndexKeyRefused):
        look_at_index(client_for(fake), settings, KOSPI, TODAY)
