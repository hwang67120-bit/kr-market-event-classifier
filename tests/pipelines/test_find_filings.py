import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from kmec.domain.categories import load_categories
from kmec.domain.document import Document
from kmec.domain.evidence import Evidence
from kmec.domain.filing_query import FilingQuery, InvalidFilingQuery
from kmec.domain.label import Label
from kmec.domain.result_row import Classification, ResultRow
from kmec.domain.settings import load_settings
from kmec.label.rules import load_rules
from kmec.pipelines import find_filings as find_filings_pipeline
from kmec.pipelines.find_filings import (
    CANNOT_RUN,
    ROWS_SHOWN_BY_DEFAULT,
    SEARCHED,
    SIMILAR_COMPANIES_SHOWN,
    category_key,
    conditions_text,
    find_filings,
    report_lines,
    row_lines,
    similar_companies_text,
)
from kmec.pipelines.label_rules import label_filings_by_rules
from kmec.store.db import SCHEMA_VERSION, _TABLES_BY_VERSION, add_document, connect
from kmec.store.labels import add_label

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 9, 0, 0, tzinfo=timezone.utc)
VIEWER = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo="

# 시험용으로 지어낸 공시: (번호, 회사, 날짜, 제목, 실제 규칙 파일이 붙여야 하는 범주)
FILINGS = [
    (1, "가나전자", 5, "주요사항보고서(유상증자결정)", "financing"),
    (2, "가나전자", 6, "사업보고서", "other"),
    (3, "다라화학", 6, "[기재정정]주요사항보고서(유상증자결정)", "financing"),
    (4, "다라화학", 7, "단일판매ㆍ공급계약체결", "contract"),
    (5, "마바건설", 7, "현금ㆍ현물배당결정", "shareholder_return"),
]


def raw_key(number: int, day: int) -> str:
    return f"202601{day:02d}{number:06d}"


def filing(number: int, company: str, day: int, title: str) -> Document:
    return Document(f"dart:{raw_key(number, day)}", "dart", f"00000{number}", company, title, date(2026, 1, day))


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
def categories(settings):
    return load_categories(settings.categories_file)


def store_filings(settings, with_rule_labels: bool = True) -> None:
    conn = connect(settings.db_file)
    for number, company, day, title, _ in FILINGS:
        add_document(conn, filing(number, company, day, title), raw_key(number, day))
    if with_rule_labels:
        categories = load_categories(settings.categories_file)
        label_filings_by_rules(settings, conn, categories, load_rules(settings.rules_file, categories),
                               now=lambda: NOW)
    conn.close()


@pytest.fixture
def stored(settings):
    store_filings(settings)
    return settings


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def titles(found) -> list[str]:
    return [row.document.title for row in found.rows]


# ── 찾기 ──────────────────────────────────────────────────────────────────────

def test_without_conditions_every_filing_comes_newest_first(stored):
    found = find_filings(stored, FilingQuery())
    assert (found.stored, found.found_count, found.without_category) == (5, 5, 0)
    assert [(row.document.pub_date.day, row.document.corp_name) for row in found.rows] == [
        (7, "마바건설"), (7, "다라화학"), (6, "다라화학"), (6, "가나전자"), (5, "가나전자")]
    assert found.labeler == "rule:v1"


def test_each_row_carries_the_category_the_rules_gave(stored):
    found = find_filings(stored, FilingQuery())
    assert {row.document.title: row.classification.category for row in found.rows} == {
        title: category for _, _, _, title, category in FILINGS}
    assert {row.classification.labeler for row in found.rows} == {"rule:v1"}


def test_a_row_carries_the_category_name_the_evidence_and_the_source_address(stored):
    (row,) = find_filings(stored, FilingQuery(company="마바건설")).rows
    assert row.document.source_url == VIEWER + raw_key(5, 7)
    assert (row.classification.category, row.classification.category_name) == ("shareholder_return", "배당·자사주")
    assert row.classification.evidence.terms == ("배당",)
    assert row.classification.evidence.phrases == ("배당",)
    assert "배당" in row.classification.evidence.reason


def test_conditions_are_all_applied(stored):
    assert titles(find_filings(stored, FilingQuery(company="가나전자"))) == ["사업보고서", "주요사항보고서(유상증자결정)"]
    assert titles(find_filings(stored, FilingQuery(categories=("financing",)))) == [
        "[기재정정]주요사항보고서(유상증자결정)", "주요사항보고서(유상증자결정)"]
    assert titles(find_filings(stored, FilingQuery(first_day=date(2026, 1, 7)))) == [
        "현금ㆍ현물배당결정", "단일판매ㆍ공급계약체결"]
    both = FilingQuery(company="다라화학", last_day=date(2026, 1, 6), categories=("financing", "contract"))
    assert titles(find_filings(stored, both)) == ["[기재정정]주요사항보고서(유상증자결정)"]


def test_nothing_matching_gives_zero_rows_not_something_else(stored):
    found = find_filings(stored, FilingQuery(company="가나전자", categories=("legal",)))
    assert (found.stored, found.found_count, found.rows, found.similar_companies) == (5, 0, (), ())


def test_a_part_of_a_company_name_gives_zero_rows_and_the_similar_names(stored):
    found = find_filings(stored, FilingQuery(company="전자"))
    assert (found.found_count, found.rows) == (0, ())
    assert found.similar_companies == ("가나전자",)


def test_max_rows_limits_what_is_shown_but_not_what_is_counted(stored):
    found = find_filings(stored, FilingQuery(), max_rows=2)
    assert found.found_count == 5
    assert titles(found) == ["현금ㆍ현물배당결정", "단일판매ㆍ공급계약체결"]
    assert ROWS_SHOWN_BY_DEFAULT == 20


def test_filings_without_rule_labels_are_shown_without_a_classification(settings):
    store_filings(settings, with_rule_labels=False)
    found = find_filings(settings, FilingQuery())
    assert found.found_count == 5
    assert [row.classification for row in found.rows] == [None] * 5


def test_filings_without_rule_labels_are_not_called_missing_when_a_category_is_asked(settings):
    store_filings(settings, with_rule_labels=False)
    found = find_filings(settings, FilingQuery(categories=("financing",)))
    assert (found.found_count, found.without_category) == (0, 5)


def test_labels_of_other_labelers_are_not_used(settings):
    """LLM 라벨만 있는 공시는 '범주가 붙지 않은 것'이다. 공시 찾기는 규칙 라벨만 본다."""
    store_filings(settings, with_rule_labels=False)
    conn = connect(settings.db_file)
    add_label(conn, Label(filing(*FILINGS[0][:4]).doc_id, "llm:qwen3-8b:p1", "legal", 1), NOW)
    conn.close()
    found = find_filings(settings, FilingQuery(categories=("legal",)))
    assert (found.found_count, found.without_category) == (0, 5)
    assert find_filings(settings, FilingQuery(company="가나전자")).rows[-1].classification is None


def test_news_is_not_searched(stored):
    conn = connect(stored.db_file)
    news = Document("news:0123456789abcdef", "news", "000001", "가나전자", "가나전자 유상증자 소식", date(2026, 1, 8))
    add_document(conn, news, "000001:https://news.example.com/1")
    conn.close()
    found = find_filings(stored, FilingQuery(company="가나전자"))
    assert found.stored == 5
    assert all(row.document.source == "dart" for row in found.rows) and found.found_count == 2


# ── 자료를 바꾸지 않는다 ──────────────────────────────────────────────────────

def test_a_missing_database_is_not_created(settings):
    found = find_filings(settings, FilingQuery(company="가나전자"))
    assert (found.stored, found.found_count, found.rows) == (0, 0, ())
    assert not settings.db_file.exists() and not settings.data_dir.exists()


def test_searching_leaves_the_database_file_as_it_was(stored):
    before = fingerprint(stored.db_file)
    find_filings(stored, FilingQuery())
    find_filings(stored, FilingQuery(company="가나전자", categories=("financing",)))
    assert fingerprint(stored.db_file) == before
    assert sorted(path.name for path in stored.data_dir.iterdir()) == ["kmec.db"]      # 옆에 다른 파일도 생기지 않는다


@pytest.mark.parametrize("version", range(1, SCHEMA_VERSION))
def test_an_older_database_is_searched_without_being_raised(settings, version):
    """옛 판의 파일도 그대로 읽는다. 새 판으로 올리지 않는다 (실제 자료가 저절로 바뀌지 않게)."""
    settings.data_dir.mkdir(parents=True)
    old = sqlite3.connect(settings.db_file)
    old.executescript("".join(_TABLES_BY_VERSION[:version]) + f"PRAGMA user_version = {version};")
    old.execute("INSERT INTO document (doc_id, source, raw_key, stock_code, corp_name, title, pub_date)"
                " VALUES ('dart:20260105000001', 'dart', '20260105000001', '000001', '가나전자', '사업보고서',"
                " '2026-01-05')")
    old.commit()
    old.close()
    before = fingerprint(settings.db_file)
    found = find_filings(settings, FilingQuery(company="가나전자"))
    assert titles(found) == ["사업보고서"]
    assert found.rows[0].document.source_url == VIEWER + "20260105000001"
    assert fingerprint(settings.db_file) == before


def test_demo_settings_search_the_demo_folder_only(stored):
    assert find_filings(stored.for_demo(), FilingQuery()).stored == 0
    assert not stored.for_demo().data_dir.exists()


# ── 보여 주기 ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("query, text", [
    (FilingQuery(), "없음 (모든 공시)"),
    (FilingQuery(company="가나전자"), "회사 가나전자"),
    (FilingQuery(first_day=date(2026, 1, 5)), "날짜 2026-01-05~끝"),
    (FilingQuery(last_day=date(2026, 1, 7)), "날짜 처음~2026-01-07"),
    (FilingQuery(categories=("financing", "contract")), "범주 증자·감자·사채, 수주·공급계약"),
    (FilingQuery("가나전자", date(2026, 1, 5), date(2026, 1, 7), ("legal",)),
     "회사 가나전자, 날짜 2026-01-05~2026-01-07, 범주 소송·제재"),
])
def test_conditions_are_written_in_one_line(categories, query, text):
    assert conditions_text(query, categories) == text


def test_row_lines_show_the_document_the_classification_and_the_address(stored):
    (row,) = find_filings(stored, FilingQuery(company="마바건설")).rows
    assert row_lines(row) == [
        "2026-01-07 마바건설 | 현금ㆍ현물배당결정",
        "  분류: 배당·자사주 (shareholder_return), 붙인 쪽 rule:v1",
        "  근거 낱말: 배당",
        "  근거 문구: 배당",
        f"  이유: {row.classification.evidence.reason}",
        f"  원문 주소: {VIEWER}{raw_key(5, 7)}",
    ]


def test_row_lines_of_the_fallback_category_have_no_evidence_words(stored):
    row = find_filings(stored, FilingQuery(company="가나전자", categories=("other",))).rows[0]
    lines = row_lines(row)
    assert lines[1] == "  분류: 기타 (other), 붙인 쪽 rule:v1"
    assert not any(line.startswith(("  근거 낱말", "  근거 문구")) for line in lines)
    assert lines[2].startswith("  이유: ")


def test_row_lines_say_when_no_classification_is_attached(settings):
    store_filings(settings, with_rule_labels=False)
    row = find_filings(settings, FilingQuery(company="마바건설")).rows[0]
    assert row_lines(row) == ["2026-01-07 마바건설 | 현금ㆍ현물배당결정", "  분류: 아직 붙지 않음",
                              f"  원문 주소: {VIEWER}{raw_key(5, 7)}"]


def test_row_lines_show_every_note_of_the_evidence():
    """규칙의 분류 근거에는 덧붙이는 말이 없다. 다른 도구가 만든 줄에는 있을 수 있어, 손으로 만든 줄로 본다."""
    evidence = Evidence("이유입니다.", terms=("배당",), notes=("첫째 말", "둘째 말"))
    row = ResultRow(filing(5, "마바건설", 7, "현금ㆍ현물배당결정"),
                    Classification("rule:v1", "shareholder_return", "배당·자사주", evidence))
    assert row_lines(row) == [
        "2026-01-07 마바건설 | 현금ㆍ현물배당결정",
        "  분류: 배당·자사주 (shareholder_return), 붙인 쪽 rule:v1",
        "  근거 낱말: 배당",
        "  이유: 이유입니다.",
        "  덧붙이는 말: 첫째 말",
        "  덧붙이는 말: 둘째 말",
        "  원문 주소: 없음",
    ]


def test_the_report_counts_what_was_stored_found_and_shown(stored, categories):
    lines = report_lines(find_filings(stored, FilingQuery(company="가나전자"), max_rows=1), categories, "견본 자료")
    assert lines[:3] == ["자료: 견본 자료 / 조건: 회사 가나전자", "범주를 붙인 쪽: rule:v1",
                         "저장된 공시 5건 가운데 조건에 모두 맞는 것 2건 (보여 주는 것 1건)"]
    assert lines[3] == "2026-01-06 가나전자 | 사업보고서"
    assert not any("주요사항보고서" in line for line in lines)


def test_the_report_says_when_nothing_is_stored(settings, categories):
    lines = report_lines(find_filings(settings, FilingQuery()), categories, "실제 자료")
    assert lines == ["자료: 실제 자료 / 조건: 없음 (모든 공시)", "범주를 붙인 쪽: rule:v1", "저장된 공시가 없습니다."]


def test_the_report_says_zero_when_nothing_matches(stored, categories):
    lines = report_lines(find_filings(stored, FilingQuery(categories=("legal",))), categories, "실제 자료")
    assert lines == ["자료: 실제 자료 / 조건: 범주 소송·제재", "범주를 붙인 쪽: rule:v1",
                     "저장된 공시 5건 가운데 조건에 모두 맞는 것 0건 (보여 주는 것 0건)"]


def test_the_report_names_similar_companies_without_showing_their_filings(stored, categories):
    lines = report_lines(find_filings(stored, FilingQuery(company="전자")), categories, "실제 자료")
    assert lines[2] == "저장된 공시 5건 가운데 조건에 모두 맞는 것 0건 (보여 주는 것 0건)"
    assert lines[3] == "이름이 \"전자\"인 회사의 공시는 없습니다. 이름에 그 말이 든 회사: 가나전자"
    assert len(lines) == 4


def test_up_to_ten_similar_companies_are_written_without_a_remainder():
    assert SIMILAR_COMPANIES_SHOWN == 10
    names = [f"가나{number:02d}" for number in range(1, 11)]
    text = similar_companies_text("가나", names)
    assert text == "이름이 \"가나\"인 회사의 공시는 없습니다. 이름에 그 말이 든 회사: " + ", ".join(names)


def test_more_than_ten_similar_companies_say_how_many_are_left_out():
    names = [f"가나{number:02d}" for number in range(1, 14)]
    text = similar_companies_text("가나", names)
    assert text.endswith("가나09, 가나10 외 3곳")
    assert "가나11" not in text


def test_the_report_says_how_many_filings_could_not_be_checked(settings, categories):
    store_filings(settings, with_rule_labels=False)
    lines = report_lines(find_filings(settings, FilingQuery(categories=("financing",))), categories, "실제 자료")
    assert lines[2] == "저장된 공시 5건 가운데 조건에 모두 맞는 것 0건 (보여 주는 것 0건)"
    assert lines[3].startswith("범주가 아직 붙지 않아 살피지 못한 공시 5건")
    assert len(lines) == 4


# ── 명령 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("written, key", [("financing", "financing"), ("증자·감자·사채", "financing"),
                                          ("기타", "other"), ("shareholder_return", "shareholder_return")])
def test_a_category_can_be_written_by_key_or_by_name(categories, written, key):
    assert category_key(written, categories) == key


@pytest.mark.parametrize("written", ["", "증자", "FINANCING", "parse_fail", "없는 범주"])
def test_an_unknown_category_is_refused_with_the_list(categories, written):
    with pytest.raises(InvalidFilingQuery) as error:
        category_key(written, categories)
    assert "증자·감자·사채(financing)" in str(error.value)


def test_main_shows_the_found_filings(stored, capsys):
    assert find_filings_pipeline.main(["--company", "다라화학", "--category", "수주·공급계약"]) == SEARCHED
    out = capsys.readouterr().out
    assert "[공시 찾기] 자료: 실제 자료 / 조건: 회사 다라화학, 범주 수주·공급계약" in out
    assert "[공시 찾기] 저장된 공시 5건 가운데 조건에 모두 맞는 것 1건 (보여 주는 것 1건)" in out
    assert "[공시 찾기] 2026-01-07 다라화학 | 단일판매ㆍ공급계약체결" in out
    assert "유상증자" not in out
    assert all(line.startswith("[공시 찾기] ") for line in out.splitlines())


def test_main_takes_days_several_categories_and_a_limit(stored, capsys):
    argv = ["--from", "2026-01-06", "--to", "2026-01-07", "--category", "financing", "--category", "contract",
            "--limit", "1"]
    assert find_filings_pipeline.main(argv) == SEARCHED
    out = capsys.readouterr().out
    assert "조건: 날짜 2026-01-06~2026-01-07, 범주 증자·감자·사채, 수주·공급계약" in out
    assert "조건에 모두 맞는 것 2건 (보여 주는 것 1건)" in out
    assert "단일판매ㆍ공급계약체결" in out and "[기재정정]" not in out


def test_main_with_demo_reads_the_demo_folder(stored, capsys):
    assert find_filings_pipeline.main(["--demo"]) == SEARCHED
    out = capsys.readouterr().out
    assert "자료: 견본 자료" in out and "저장된 공시가 없습니다." in out
    assert not stored.for_demo().data_dir.exists()


def test_main_without_a_database_says_nothing_is_stored_and_makes_no_file(repo, settings, capsys):
    assert find_filings_pipeline.main([]) == SEARCHED
    assert "저장된 공시가 없습니다." in capsys.readouterr().out
    assert not settings.data_dir.exists()


def test_main_does_not_change_the_database(stored, capsys):
    before = fingerprint(stored.db_file)
    assert find_filings_pipeline.main(["--category", "financing"]) == SEARCHED
    assert fingerprint(stored.db_file) == before


@pytest.mark.parametrize("argv, said", [
    (["--category", "없는 범주"], "범주 목록에 없습니다"),
    (["--from", "2026-01-08", "--to", "2026-01-07"], "첫날이 끝날보다 늦습니다"),
])
def test_main_stops_on_conditions_it_cannot_use(stored, capsys, argv, said):
    assert find_filings_pipeline.main(argv) == CANNOT_RUN
    out = capsys.readouterr().out
    assert "[공시 찾기] 실행할 수 없음: " in out and said in out
    assert "저장된 공시" not in out


def test_main_stops_on_a_file_that_is_not_this_database(settings, capsys):
    settings.data_dir.mkdir(parents=True)
    other = sqlite3.connect(settings.db_file)
    other.execute("CREATE TABLE something (x)")
    other.close()
    assert find_filings_pipeline.main([]) == CANNOT_RUN
    assert "실행할 수 없음" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--limit", "0"], ["--limit", "많이"], ["--from", "어제"], ["--to", "2026-13-01"],
                                  ["가나전자"], ["--unknown"]])
def test_main_rejects_bad_arguments(repo, argv):
    with pytest.raises(SystemExit):
        find_filings_pipeline.main(argv)


def test_the_documented_command_line_really_starts():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.find_filings", "--help"],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "--company" in done.stdout and "--demo" in done.stdout
