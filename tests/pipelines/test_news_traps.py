"""함정 검사. 아래 제목은 모두 지어낸 것이다."""
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from kmec.domain.settings import load_settings
from kmec.domain.stocks import Stock, load_stocks
from kmec.domain.traps import InvalidTraps, Trap, load_traps
from kmec.pipelines import news_traps
from kmec.pipelines.news_traps import KindScore, TrapOutcome, run_traps, scores_by_kind
from kmec.store.db import connect, count_documents, count_excluded
from kmec.store.raw_files import iter_raw

REPO_ROOT = Path(__file__).resolve().parents[2]
CAR = Stock("000001", "시험자동차", "시험차", lookalikes=("시험차증권",))
MAKER = Stock("000002", "시험전자", "시험전자")
STOCKS = (CAR, MAKER)

REAL = Trap("000001", "<b>시험차</b>, 신차 출시", should_be_kept=True, kind="회사의 사건")
MARKET = Trap("000001", "코스피 상승 마감", should_be_kept=False, kind="시장 기사")
OTHER = Trap("000001", "시험차증권, 대표이사 선임", should_be_kept=False, kind="비슷한 다른 회사")
SHORT_NAME = Trap("000002", "시전, 공급계약 체결", should_be_kept=True, kind="줄인 이름")      # 정제가 놓친다
OFF_TOPIC = Trap("000002", "시험전자 출신 창업가", should_be_kept=False, kind="회사의 일이 아님")  # 정제가 놓친다


# ── 함정 돌리기 ───────────────────────────────────────────────────────────────

def test_each_trap_is_reported_as_kept_or_dropped_with_the_reason(tmp_path):
    outcomes = run_traps([REAL, MARKET, OTHER], STOCKS, tmp_path)
    assert outcomes == [
        TrapOutcome(REAL, was_kept=True, reason=""),
        TrapOutcome(MARKET, was_kept=False, reason="종목 미확인"),
        TrapOutcome(OTHER, was_kept=False, reason="종목 미확인"),
    ]
    assert all(outcome.passed for outcome in outcomes)


def test_a_trap_the_refinement_gets_wrong_is_marked_as_failed(tmp_path):
    outcomes = run_traps([SHORT_NAME, OFF_TOPIC, REAL], STOCKS, tmp_path)
    assert [(o.was_kept, o.passed) for o in outcomes] == [(False, False), (True, False), (True, True)]
    assert outcomes[0].reason == "종목 미확인"


def test_a_trap_excluded_by_the_refinement_is_dropped_with_that_reason(tmp_path):
    blank = Trap("000001", "<b></b>", should_be_kept=False, kind="빈 제목")
    assert run_traps([blank, REAL], STOCKS, tmp_path) == [
        TrapOutcome(blank, was_kept=False, reason="empty_title"), TrapOutcome(REAL, was_kept=True, reason="")]


def test_traps_go_through_the_same_raw_files_and_database_as_real_news(tmp_path):
    """함정은 수집이 쓰는 모양의 원본으로 저장되고, 실제 정제가 DB에 넣은 문서로 판정한다."""
    run_traps([REAL, MARKET], STOCKS, tmp_path)
    records = list(iter_raw(tmp_path / "raw", "news"))
    assert [r.payload["title"] for r in records] == [REAL.title, MARKET.title]      # 제목은 받은 그대로
    assert sorted(records[0].payload) == ["corp_name", "link", "originallink", "published_at", "query",
                                          "stock_code", "title"]
    assert records[0].key == "000001:https://trap.invalid/1"
    conn = connect(tmp_path / "traps.db")
    assert (count_documents(conn, "news"), count_excluded(conn, "news")) == (2, 0)    # 걸러진 것도 문서로는 있다
    conn.close()


def test_the_same_title_for_two_stocks_is_judged_per_stock(tmp_path):
    both = "시험차·시험전자, 공동 개발"
    outcomes = run_traps([Trap("000001", both, True, "두 회사"), Trap("000002", both, True, "두 회사"),
                          Trap("000002", "시험차, 신차 출시", False, "엉뚱한 종목")], STOCKS, tmp_path)
    assert [o.was_kept for o in outcomes] == [True, True, False]


def test_lookalikes_come_from_the_stock_list(tmp_path):
    without_list = [replace(stock, lookalikes=()) for stock in STOCKS]
    assert run_traps([OTHER], without_list, tmp_path)[0].was_kept is True       # 목록이 없으면 가짜가 남는다


def test_aliases_come_from_the_stock_list(tmp_path):
    assert run_traps([SHORT_NAME], STOCKS, tmp_path / "without")[0].was_kept is False
    with_alias = [CAR, replace(MAKER, aliases=("시전",))]
    assert run_traps([SHORT_NAME], with_alias, tmp_path / "with")[0].passed is True   # 적어 두면 진짜가 남는다


def test_a_trap_for_an_unknown_stock_is_refused(tmp_path):
    with pytest.raises(InvalidTraps) as caught:
        run_traps([REAL, Trap("999999", "제목", True, "회사의 사건")], STOCKS, tmp_path)
    assert "999999" in str(caught.value)
    assert not (tmp_path / "raw").exists()                                       # 아무것도 쓰지 않고 멈춘다


# ── 점수 ──────────────────────────────────────────────────────────────────────

def test_scores_are_counted_per_kind_with_real_ones_first(tmp_path):
    another_market = replace(MARKET, title="증시 하락 마감")
    outcomes = run_traps([MARKET, SHORT_NAME, REAL, another_market, OFF_TOPIC], STOCKS, tmp_path)
    assert scores_by_kind(outcomes) == [
        KindScore("줄인 이름", should_be_kept=True, passed=0, total=1),
        KindScore("회사의 사건", should_be_kept=True, passed=1, total=1),
        KindScore("시장 기사", should_be_kept=False, passed=2, total=2),
        KindScore("회사의 일이 아님", should_be_kept=False, passed=0, total=1),
    ]


def test_the_same_kind_name_on_both_sides_is_scored_separately(tmp_path):
    outcomes = run_traps([replace(REAL, kind="섞인 종류"), replace(MARKET, kind="섞인 종류")], STOCKS, tmp_path)
    assert scores_by_kind(outcomes) == [KindScore("섞인 종류", True, 1, 1), KindScore("섞인 종류", False, 1, 1)]


# ── 명령 ──────────────────────────────────────────────────────────────────────

TRAP_TEXT = """
[[traps]]
stock = "000001"
title = "<b>시험차</b>, 신차 출시"
expect = "keep"
kind = "회사의 사건"

[[traps]]
stock = "000001"
title = "코스피 상승 마감"
expect = "drop"
kind = "시장 기사"

[[traps]]
stock = "000001"
title = "시험차증권, 대표이사 선임"
expect = "drop"
kind = "비슷한 다른 회사"
"""
STOCK_TEXT = '[[stocks]]\ncode = "000001"\nname = "시험자동차"\nquery = "시험차"\nlookalikes = ["시험차증권"]\n'
MISSED = '\n[[traps]]\nstock = "000001"\ntitle = "시험차 타고 떠나는 여행"\nexpect = "drop"\nkind = "회사의 일이 아님"\n' \
         '\n[[traps]]\nstock = "000001"\ntitle = "시차, 신차 출시"\nexpect = "keep"\nkind = "줄인 이름"\n'


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에 시험용 종목과 함정을 넣는다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs")
    (tmp_path / "repo" / "configs" / "stocks.toml").write_text(STOCK_TEXT, encoding="utf-8")
    (tmp_path / "repo" / "configs" / "news_traps.toml").write_text(TRAP_TEXT, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


def test_main_passes_when_every_trap_is_judged_right(repo, capsys):
    assert news_traps.main([]) == 0
    out = capsys.readouterr().out
    assert "진짜 (남아야 함): 1개 중 1개 남음" in out
    assert "가짜 (걸러져야 함): 2개 중 2개 걸러 냄" in out
    assert "시장 기사: 1/1" in out and "비슷한 다른 회사: 1/1" in out
    assert "결과: 3개 중 3개 맞음" in out and "틀림" not in out


def test_main_fails_and_names_the_traps_it_got_wrong(repo, capsys):
    with open(repo / "configs" / "news_traps.toml", "a", encoding="utf-8") as handle:
        handle.write(MISSED)
    assert news_traps.main([]) == 1
    out = capsys.readouterr().out
    assert "진짜 (남아야 함): 2개 중 1개 남음" in out
    assert "가짜 (걸러져야 함): 3개 중 2개 걸러 냄" in out
    assert "틀림 — 가짜인데 남음: 000001 [회사의 일이 아님] 시험차 타고 떠나는 여행" in out
    assert "틀림 — 진짜인데 걸러짐 (사유 종목 미확인): 000001 [줄인 이름] 시차, 신차 출시" in out
    assert "결과: 5개 중 3개 맞음, 2개 틀림" in out


def test_main_never_touches_the_data_folder(repo):
    """함정은 임시 폴더에서만 돈다. 실제 자료가 쌓이는 폴더는 만들어지지도 않는다."""
    news_traps.main([])
    assert not load_settings(repo / "configs").data_dir.exists()


def test_main_rejects_arguments(repo):
    with pytest.raises(SystemExit):
        news_traps.main(["--unknown"])


def test_the_documented_command_line_really_starts():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.news_traps", "--help"],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "함정" in done.stdout


# ── 저장소에 실제로 들어 있는 함정 ────────────────────────────────────────────

# 지금 정제가 놓치는 것을 알고도 넣어 둔 함정 종류. 정제가 나아져 맞히게 되면 이 시험이 알려 준다.
KNOWN_MISSED_KINDS = {"적어 두지 않은 줄인 이름", "이름은 있지만 회사의 일이 아닌 제목"}


def test_real_traps_are_judged_right_except_the_known_weak_kinds(tmp_path):
    settings = load_settings(REPO_ROOT / "configs")
    traps = load_traps(settings.news_traps_file)
    outcomes = run_traps(traps, load_stocks(settings.stocks_file), tmp_path)
    wrong = [o.trap for o in outcomes if not o.passed]
    expected_wrong = [trap for trap in traps if trap.kind in KNOWN_MISSED_KINDS]
    assert wrong == expected_wrong
    assert len(traps) >= 60 and len(expected_wrong) == 6


def test_real_traps_have_both_sides_and_several_kinds():
    traps = load_traps(load_settings(REPO_ROOT / "configs").news_traps_file)
    assert sum(trap.should_be_kept for trap in traps) >= 20
    assert sum(not trap.should_be_kept for trap in traps) >= 20
    assert len({trap.kind for trap in traps}) >= 10
