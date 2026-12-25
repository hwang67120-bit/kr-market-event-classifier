"""쉬운 설명 도구와 명령: 사전에 있는 글만 보여 주고, 없는 말에는 없다고 답하는지."""
import ast
import hashlib
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from kmec.domain.categories import Category, load_categories
from kmec.domain.explanation_lookup import MAX_WORD_CHARS, WordLookup
from kmec.domain.explanations import FULL, NOT_NEEDED, PARTIAL, Explanation, Source, load_explanations
from kmec.domain.settings import load_settings
from kmec.pipelines import explain_word as explain_word_pipeline
from kmec.pipelines.explain_word import (
    CANNOT_RUN,
    LOOKED_UP,
    REWRITTEN_NOTE,
    explain_word,
    explanation_lines,
    found_text,
    open_dictionary,
    report_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. data 폴더는 만들지 않는다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def dictionary(settings):
    return open_dictionary(settings)


def files_under(folder: Path) -> dict[str, str]:
    """폴더 안의 모든 파일과 그 내용의 지문."""
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def run(*arguments: str) -> int:
    return explain_word_pipeline.main(list(arguments))


# ── 도구: 실제 사전으로 ───────────────────────────────────────────────────────

def test_the_tool_gives_the_text_that_is_written_in_the_dictionary_file(settings):
    categories = load_categories(settings.categories_file)
    written_in_file = load_explanations(settings.explanations_file, categories).of("financing")
    found = explain_word(settings, "유상증자")
    assert found.category == categories.get("financing")
    assert found.explanation == written_in_file and found.names_a_category is False


@pytest.mark.parametrize("word, category", [
    ("유상증자", "financing"), ("전환사채", "financing"), ("감자", "financing"),
    ("배당", "shareholder_return"), ("자사주", "shareholder_return"),
    ("소송", "legal"), ("과징금", "legal"),
    ("수주", "contract"), ("합병", "mna"), ("대표이사", "management"),
    ("잠정실적", "earnings"), ("임원", "ownership"), ("칼럼", "other"),
    ("지분변동", "ownership"), ("경영진변경", "management"),      # 이름을 띄어 쓰지 않아도 찾는다
])
def test_a_word_the_real_dictionary_explains_leads_to_its_category(settings, word, category):
    found = explain_word(settings, word)
    assert [found_category.key for found_category in found.categories] == [category]
    assert found.explanation.category == category


@pytest.mark.parametrize("word", [
    "양자컴퓨터", "비트코인", "공매도", "PER",       # 사전이 다루지 않는 말
    "무상증자", "자기주식", "영업이익", "흡수합병",  # 주식의 말이지만 사전의 글에는 없다
    "가나다전자", "선박",                            # 지어낸 예시 제목에만 나온다
    "시황", "양수도",                                # 프롬프트에 들어가는 글에만 나온다
    "유상증자가", "배당이란",                        # 토씨가 붙어 사전의 글과 다르다
])
def test_trap_a_word_the_real_dictionary_does_not_have_gets_no_explanation(settings, word):
    found = explain_word(settings, word)
    assert (found.categories, found.explanation) == ((), None)


@pytest.mark.parametrize("word, at_least", [("주식", 3), ("회사", 8), ("이익", 2), ("결정", 3)])
def test_trap_a_word_in_several_real_explanations_gets_no_explanation(settings, word, at_least):
    found = explain_word(settings, word)
    assert len(found.categories) >= at_least and found.explanation is None


def test_every_real_category_is_found_by_its_key_and_by_its_name(settings, dictionary):
    for category in dictionary.categories.categories:
        for written in (category.key, category.name):
            found = dictionary.look_up(written)
            assert found.names_a_category and found.categories == (category,)
            assert found.explanation == dictionary.explanations.of(category.key)


def test_one_dictionary_answers_many_words(dictionary):
    assert [dictionary.look_up(word).explanation is not None for word in ("배당", "양자컴퓨터", "소송")] \
        == [True, False, True]


def test_the_tool_calls_only_the_dictionary_and_never_the_llm_the_store_or_the_collectors():
    """쉬운 설명은 사전의 글만 보여 준다. 그래서 이 파일은 domain과, 글자 표를 맞추는 것만 부른다."""
    tree = ast.parse(Path(explain_word_pipeline.__file__).read_text(encoding="utf-8"))
    called = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    ours = {module for module in called if module.startswith("kmec.")}
    assert ours and all(module.startswith("kmec.domain.") or module == "kmec.pipelines.text_streams" for module in ours)
    assert not any(isinstance(node, ast.Import) and any(alias.name.startswith("kmec") for alias in node.names)
                   for node in ast.walk(tree))


def test_the_tool_writes_nothing(repo, settings):
    before = files_under(repo)
    explain_word(settings, "유상증자")
    explain_word(settings, "양자컴퓨터")
    assert files_under(repo) == before and not (repo / "data").exists()


# ── 글로 바꾸기 ───────────────────────────────────────────────────────────────

LEGAL = Category("legal", "소송·제재", "소송, 벌금")
CONTRACT = Category("contract", "수주·공급계약", "수주")
GUIDE = Source("공시 안내 12쪽", "https://example.org/guide")
LAW = Source("상법 제1조", "https://example.org/law")
LEGAL_EXPLAINED = Explanation("legal", "재판을 걸었거나 당했다는 소식입니다.", "가나다, 과징금 부과", PARTIAL,
                              "벌금은 확인하지 못했다.", (GUIDE, LAW))
READ_ON = date(2026, 12, 23)


def test_the_explanation_is_written_with_its_example_its_check_and_its_sources():
    assert explanation_lines(LEGAL, LEGAL_EXPLAINED, READ_ON) == [
        "  범주: 소송·제재 (legal)",
        "  쉬운 설명: 재판을 걸었거나 당했다는 소식입니다.",
        "  예시 (지어낸 제목): 가나다, 과징금 부과",
        "  출처 확인: 일부만 공식 출처에서 읽음",
        "  출처 메모: 벌금은 확인하지 못했다.",
        "  출처: 공시 안내 12쪽 | https://example.org/guide",
        "  출처: 상법 제1조 | https://example.org/law",
        "  출처를 읽은 날: 2026-12-23",
    ]


def test_an_explanation_without_a_note_has_no_note_line():
    fully_checked = Explanation("legal", "재판 소식입니다.", "가나다, 소송 제기", FULL, "", (GUIDE,))
    lines = explanation_lines(LEGAL, fully_checked, READ_ON)
    assert "  출처 확인: 설명의 내용을 모두 공식 출처에서 읽음" in lines
    assert not any("출처 메모" in line for line in lines)


def test_an_explanation_without_a_source_shows_no_source_and_no_reading_day():
    ours = Explanation("legal", "재판 소식입니다.", "가나다, 소송 제기", NOT_NEEDED, "이 프로젝트가 정한 범주다.")
    lines = explanation_lines(LEGAL, ours, READ_ON)
    assert lines[-2:] == ["  출처 확인: 이 프로젝트가 정한 범주라 공식 정의가 없음", "  출처 메모: 이 프로젝트가 정한 범주다."]
    assert not any("출처:" in line or "읽은 날" in line for line in lines)


def test_a_category_that_was_asked_by_name_is_said_to_be_a_category(dictionary):
    lookup = WordLookup("소송·제재", True, (LEGAL,), LEGAL_EXPLAINED)
    assert found_text(lookup, dictionary.categories) == '범주 "소송·제재"의 설명입니다.'


def test_a_word_is_said_to_have_no_explanation_of_its_own(dictionary):
    text = found_text(WordLookup("과징금", False, (LEGAL,), LEGAL_EXPLAINED), dictionary.categories)
    assert '범주 "소송·제재"의 이름이나 쉬운 설명에 나옵니다' in text
    assert "낱말 하나만의 설명은 사전에 없어" in text


def test_a_word_in_several_categories_names_them_and_shows_no_explanation(dictionary):
    lookup = WordLookup("소식", False, (CONTRACT, LEGAL), None)
    text = found_text(lookup, dictionary.categories)
    assert "범주 2개의 이름이나 쉬운 설명에 나옵니다 (수주·공급계약, 소송·제재)" in text
    assert "설명을 보여 주지 않습니다" in text
    assert report_lines(lookup, dictionary) == ["[쉬운 설명] 물은 말: 소식", f"[쉬운 설명] {text}"]


def test_a_word_that_is_not_in_the_dictionary_is_said_to_be_missing_with_what_the_dictionary_has(dictionary):
    lookup = WordLookup("양자컴퓨터", False, (), None)
    text = found_text(lookup, dictionary.categories)
    assert text.startswith("쉬운 설명 사전에 없는 말입니다. 뜻을 지어내어 답하지 않습니다.")
    assert text.endswith("사전에 있는 범주: 실적, 증자·감자·사채, 수주·공급계약, 소송·제재, 인수·합병·분할, "
                         "배당·자사주, 지분 변동, 경영진 변경, 기타")
    assert report_lines(lookup, dictionary) == ["[쉬운 설명] 물은 말: 양자컴퓨터", f"[쉬운 설명] {text}"]


def test_the_report_shows_the_word_then_what_was_found_then_the_explanation(dictionary):
    lookup = WordLookup("과징금", False, (LEGAL,), LEGAL_EXPLAINED)
    lines = report_lines(lookup, dictionary)
    assert lines[0] == "[쉬운 설명] 물은 말: 과징금"
    assert lines[1] == f"[쉬운 설명] {found_text(lookup, dictionary.categories)}"
    assert lines[2:] == explanation_lines(LEGAL, LEGAL_EXPLAINED, dictionary.explanations.sources_read_on)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_the_command_explains_each_word_and_ends_with_zero(repo, capsys):
    assert run("유상증자", "배당·자사주") == LOOKED_UP == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "[쉬운 설명] 쉬운 설명 사전 2판 (범주 9개의 설명)"
    assert lines[1] == "[쉬운 설명] 물은 말: 유상증자"
    assert "  범주: 증자·감자·사채 (financing)" in lines and "  범주: 배당·자사주 (shareholder_return)" in lines
    assert out.index("물은 말: 유상증자") < out.index("(financing)") < out.index("물은 말: 배당·자사주") \
        < out.index("(shareholder_return)")
    assert lines[-1] == f"[쉬운 설명] {REWRITTEN_NOTE}"
    assert out.count(REWRITTEN_NOTE) == 1


def test_the_command_shows_the_easy_text_of_the_dictionary_file_and_where_it_was_checked(repo, settings, capsys):
    financing = open_dictionary(settings).explanations.of("financing")
    assert run("유상증자") == LOOKED_UP
    out = capsys.readouterr().out
    assert f"  쉬운 설명: {financing.easy}" in out
    assert f"  예시 (지어낸 제목): {financing.example}" in out
    assert "  출처 확인: 설명의 내용을 모두 공식 출처에서 읽음" in out
    for source in financing.sources:
        assert f"  출처: {source.name} | {source.url}" in out
    assert "  출처를 읽은 날: 2026-12-23" in out


def test_a_word_that_is_not_in_the_dictionary_still_ends_with_zero_and_shows_no_explanation(repo, capsys):
    assert run("양자컴퓨터") == LOOKED_UP
    out = capsys.readouterr().out
    assert "[쉬운 설명] 물은 말: 양자컴퓨터" in out and "쉬운 설명 사전에 없는 말입니다" in out
    assert "  쉬운 설명:" not in out and "  범주:" not in out
    assert REWRITTEN_NOTE not in out                       # 보여 준 설명이 없으면 설명에 붙는 말도 없다


def test_a_word_in_several_categories_shows_their_names_only(repo, capsys):
    assert run("주식") == LOOKED_UP
    out = capsys.readouterr().out
    assert "범주 3개의 이름이나 쉬운 설명에 나옵니다 (증자·감자·사채, 배당·자사주, 지분 변동)" in out
    assert "  쉬운 설명:" not in out and REWRITTEN_NOTE not in out


def test_found_and_missing_words_can_be_asked_together(repo, capsys):
    assert run("양자컴퓨터", "소송", "주식") == LOOKED_UP
    out = capsys.readouterr().out
    assert out.count("  쉬운 설명:") == 1 and "  범주: 소송·제재 (legal)" in out
    assert out.count("물은 말:") == 3 and out.count(REWRITTEN_NOTE) == 1


@pytest.mark.parametrize("arguments, reason", [
    (["가"], "찾을 말이 너무 짧습니다"),
    (["   "], "찾을 말이 너무 짧습니다"),
    (["유상증자", ""], "찾을 말이 너무 짧습니다"),
    (["가" * (MAX_WORD_CHARS + 1)], "찾을 말이 너무 깁니다"),
])
def test_a_run_that_cannot_start_says_why_and_explains_nothing(repo, capsys, arguments, reason):
    assert run(*arguments) == CANNOT_RUN == 2
    out = capsys.readouterr().out
    assert "[쉬운 설명] 실행할 수 없음" in out and reason in out
    assert "물은 말" not in out and "쉬운 설명 사전 2판" not in out   # 하나라도 잘못이면 아무것도 찾지 않는다


@pytest.mark.parametrize("file_name", ["categories.toml", "explanations.toml", "base.toml"])
def test_a_settings_file_with_the_wrong_content_is_reported(repo, capsys, file_name):
    (repo / "configs" / file_name).write_text("version = 1\n", encoding="utf-8")   # 있어야 할 항목이 없다
    assert run("유상증자") == CANNOT_RUN
    out = capsys.readouterr().out
    assert "[쉬운 설명] 실행할 수 없음: " in out and "물은 말" not in out
    assert len(out.strip().splitlines()) == 1 and len(out.strip()) > len("[쉬운 설명] 실행할 수 없음: ")


def test_a_dictionary_written_for_another_category_list_is_not_shown(repo, capsys):
    path = repo / "configs" / "explanations.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("category_version = 1", "category_version = 7"),
                    encoding="utf-8")
    assert run("유상증자") == CANNOT_RUN
    out = capsys.readouterr().out
    assert "범주 7판에 맞춰 쓴 것" in out and "  쉬운 설명:" not in out


def test_the_command_needs_at_least_one_word(repo):
    with pytest.raises(SystemExit):
        run()


def test_the_command_writes_nothing(repo, capsys):
    before = files_under(repo)
    assert run("유상증자", "양자컴퓨터") == LOOKED_UP
    assert files_under(repo) == before and not (repo / "data").exists()


def test_the_command_runs_as_a_program_and_prints_korean(repo):
    environment = {**os.environ, "PYTHONIOENCODING": "cp949"}
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.explain_word", "유상증자"],
                          capture_output=True, env=environment, cwd=repo, timeout=60)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "  범주: 증자·감자·사채 (financing)" in done.stdout.decode("utf-8")
