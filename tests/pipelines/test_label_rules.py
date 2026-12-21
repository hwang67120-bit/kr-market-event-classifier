import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from kmec.domain.categories import load_categories
from kmec.domain.document import Document, news_doc_id
from kmec.domain.label import Label
from kmec.domain.settings import load_settings
from kmec.label.rules import load_rules
from kmec.pipelines import label_rules as label_rules_pipeline
from kmec.pipelines.label_rules import (
    LabelCountMismatch,
    RulesChangedWithoutNewVersion,
    label_filings_by_rules,
)
from kmec.store.db import add_document, connect
from kmec.store.labels import add_label, count_labels, get_label
from kmec.store.runs import last_run

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)

# 시험용으로 지어낸 공시 제목과, 실제 규칙 파일이 붙여야 하는 범주
TITLES = [
    ("주요사항보고서(유상증자결정)", "financing"),
    ("[기재정정]주요사항보고서(유상증자결정)", "financing"),
    ("단일판매ㆍ공급계약체결", "contract"),
    ("사업보고서", "other"),
    ("사업보고서", "other"),
    ("분기보고서", "other"),
]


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


@pytest.fixture
def rules(settings, categories):
    return load_rules(settings.rules_file, categories)


@pytest.fixture
def conn(settings):
    connection = connect(settings.db_file)
    yield connection
    connection.close()


def add_filing(conn, number: int, title: str) -> Document:
    document = Document(f"dart:20260102{number:06d}", "dart", f"{number:06d}", f"시험회사{number}",
                        title, date(2026, 1, 2))
    add_document(conn, document, f"20260102{number:06d}")
    return document


@pytest.fixture
def filings(conn):
    return [add_filing(conn, number, title) for number, (title, _) in enumerate(TITLES, 1)]


def bump_rules_version(repo) -> None:
    path = repo / "configs" / "label_rules.toml"
    text = path.read_text(encoding="utf-8")
    assert text.count("\nversion = 1\n") == 1
    path.write_text(text.replace("\nversion = 1\n", "\nversion = 2\n"), encoding="utf-8")


def move_keyword_to_legal(repo, keyword: str) -> None:
    """규칙을 고친다: 한 낱말을 원래 규칙에서 빼서 소송 규칙으로 옮긴다."""
    path = repo / "configs" / "label_rules.toml"
    text = path.read_text(encoding="utf-8")
    assert text.count(f'"{keyword}", ') == 1 and text.count('["소송", ') == 1
    text = text.replace(f'"{keyword}", ', "").replace('["소송", ', f'["소송", "{keyword}", ')
    path.write_text(text, encoding="utf-8")


def test_every_filing_gets_one_label(settings, conn, categories, rules, filings):
    counts = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    assert (counts["documents"], counts["labeled_new"], counts["labeled_existing"]) == (6, 6, 0)
    for document, (_, expected) in zip(filings, TITLES):
        label = get_label(conn, document.doc_id, rules.labeler)
        assert label.category == expected and label.category_version == categories.version
    assert get_label(conn, filings[0].doc_id, rules.labeler).evidence == "유상증자"   # 걸린 낱말
    assert get_label(conn, filings[3].doc_id, rules.labeler).evidence is None         # 걸린 것이 없음


def test_counts_list_every_category_in_order_even_when_zero(settings, conn, categories, rules, filings):
    counts = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    assert list(counts["by_category"]) == list(categories.keys)
    assert counts["by_category"]["financing"] == 2 and counts["by_category"]["contract"] == 1
    assert counts["by_category"]["other"] == 3 and counts["by_category"]["legal"] == 0
    assert sum(counts["by_category"].values()) == counts["documents"]


def test_the_run_is_recorded(settings, conn, categories, rules, filings):
    counts = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    run = last_run(conn, "label_rules")
    assert run["status"] == "ok" and run["counts"] == counts
    assert run["config"] == {"source": "dart", "labeler": rules.labeler,
                             "rules_version": rules.version, "category_version": categories.version}
    labeled_by = {row[0] for row in conn.execute("SELECT run_id FROM label")}
    assert labeled_by == {run["run_id"]}                 # 어느 실행이 붙였는지 남는다


def test_running_again_changes_nothing(settings, conn, categories, rules, filings):
    label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    again = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW + timedelta(days=1))
    assert (again["labeled_new"], again["labeled_existing"]) == (0, 6)
    assert count_labels(conn, rules.labeler) == 6


def test_new_filings_are_labeled_on_the_next_run(settings, conn, categories, rules, filings):
    label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    late = add_filing(conn, 99, "현금ㆍ현물배당결정")
    later = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    assert (later["labeled_new"], later["labeled_existing"]) == (1, 6)
    assert get_label(conn, late.doc_id, rules.labeler).category == "shareholder_return"


def test_news_is_not_labeled_by_rules(settings, conn, categories, rules, filings):
    news = Document(news_doc_id("000001", "https://example.com/a"), "news", "000001", "시험회사1",
                    "시험회사1, 유상증자 결정", date(2026, 1, 2))
    add_document(conn, news, "https://example.com/a")
    counts = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    assert counts["documents"] == 6
    assert get_label(conn, news.doc_id, rules.labeler) is None


def test_changing_the_rules_without_a_new_version_stops_the_run(repo, settings, conn, categories,
                                                               rules, filings):
    label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    # 번호 0은 문서 번호순으로 맨 앞이라, 어긋나는 문서(번호 1)보다 먼저 라벨이 붙는다.
    late = add_filing(conn, 0, "현금ㆍ현물배당결정")
    move_keyword_to_legal(repo, "유상증자")              # version은 그대로 둔 채 규칙을 고침
    changed = load_rules(settings.rules_file, categories)
    with pytest.raises(RulesChangedWithoutNewVersion, match="version을 올리세요"):
        label_filings_by_rules(settings, conn, categories, changed, now=lambda: NOW)
    assert get_label(conn, filings[0].doc_id, rules.labeler).category == "financing"   # 있던 라벨은 그대로
    assert get_label(conn, late.doc_id, rules.labeler) is None       # 이번에 붙이려던 것은 모두 취소
    run = last_run(conn, "label_rules")
    assert run["status"] == "failed" and run["error"].startswith("RulesChangedWithoutNewVersion")


def test_a_new_rules_version_labels_side_by_side(repo, settings, conn, categories, rules, filings):
    label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    move_keyword_to_legal(repo, "유상증자")
    bump_rules_version(repo)
    newer = load_rules(settings.rules_file, categories)
    counts = label_filings_by_rules(settings, conn, categories, newer, now=lambda: NOW)
    assert newer.labeler == "rule:v2" and counts["labeled_new"] == 6
    assert get_label(conn, filings[0].doc_id, "rule:v1").category == "financing"   # 예전 라벨이 남아 있다
    assert get_label(conn, filings[0].doc_id, "rule:v2").category == "legal"


def test_a_stray_label_under_the_same_labeler_is_caught(settings, conn, categories, rules, filings):
    news = Document(news_doc_id("000001", "https://example.com/a"), "news", "000001", "시험회사1", "뉴스 제목",
                    date(2026, 1, 2))
    add_document(conn, news, "https://example.com/a")
    add_label(conn, Label(news.doc_id, rules.labeler, "other", categories.version), NOW)
    with pytest.raises(LabelCountMismatch):
        label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    assert last_run(conn, "label_rules")["status"] == "failed"


def test_no_filings_is_fine(settings, conn, categories, rules):
    counts = label_filings_by_rules(settings, conn, categories, rules, now=lambda: NOW)
    assert counts["documents"] == 0 and set(counts["by_category"].values()) == {0}


# ── 명령으로 실행 ─────────────────────────────────────────────────────────────

def test_main_prints_the_category_table_and_the_unmatched_titles(repo, conn, filings, capsys):
    conn.close()
    assert label_rules_pipeline.main(["--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "라벨러 rule:v1 (범주 1판), 공시 문서 6건" in out
    assert "이번에 새로 붙인 것 6, 이미 붙어 있던 것 0" in out
    assert "증자·감자·사채 (financing): 2건 (33.3%)" in out
    assert "소송·제재 (legal): 0건 (0.0%)" in out
    assert "기타 (other): 3건 (50.0%)" in out
    assert "기타로 간 제목 가운데 많은 것 (위에서 1개)" in out
    assert "2건  사업보고서" in out and "분기보고서" not in out   # --top 1 이라 하나만


def test_main_without_documents_reports_zero(repo, capsys):
    assert label_rules_pipeline.main([]) == 0
    out = capsys.readouterr().out
    assert "공시 문서 0건" in out and "기타 (other): 0건 (-)" in out


@pytest.mark.parametrize("argv", [["--top", "-1"], ["--top", "많이"], ["dart"], ["--unknown"]])
def test_main_rejects_bad_arguments(repo, argv):
    with pytest.raises(SystemExit):
        label_rules_pipeline.main(argv)


def test_the_documented_command_line_really_starts():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.label_rules", "--help"],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "--top" in done.stdout
