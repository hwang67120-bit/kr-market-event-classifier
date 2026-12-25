import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.categories import PARSE_FAIL, PARSE_FAIL_NAME, load_categories
from kmec.domain.evidence import Evidence
from kmec.domain.result_row import Classification
from kmec.domain.settings import load_settings
from kmec.label.rules import load_rules
from kmec.pipelines import classify_title as classify_title_pipeline
from kmec.pipelines.classify_title import (
    CANNOT_RUN,
    CLASSIFIED,
    MAX_TITLE_CHARS,
    ONLY_BY_RULE,
    TYPED_TITLE_ID,
    InvalidTitle,
    TitleClassified,
    agreement_text,
    checked_title,
    classify_title,
    open_title_classifier,
    report_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RULE, LLM_1, LLM_2 = "rule:v1", "llm:fake-model-1b:p1", "llm:fake-model-1b:p2"

# 지어낸 회사 이름 없이, 공시에서 흔히 쓰는 보고서 이름의 꼴로 적은 제목이다. 범주는 실제 규칙 파일이 붙이는 것.
RAISE = "주요사항보고서(유상증자결정)"          # financing, 낱말 "유상증자"
SUPPLY = "단일판매ㆍ공급계약체결"               # contract, 낱말 "공급계약"
MEETING = "기업설명회(IR)개최(안내공시)"        # other, 걸린 낱말 없음


def plain(category: str) -> tuple[int, bytes]:
    """모델이 범주만 답한 것처럼 꾸민 응답 (프롬프트 1판)."""
    return chat_reply(json.dumps({"category": category}))


def explained(category: str, evidence: str, reason: str) -> tuple[int, bytes]:
    """모델이 범주, 근거, 이유를 답한 것처럼 꾸민 응답 (프롬프트 2판)."""
    return chat_reply(json.dumps({"category": category, "evidence": evidence, "reason": reason},
                                 ensure_ascii=False))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소. data 폴더는 만들지 않는다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    """가짜 Ollama를 띄우고, 임시 저장소의 설정이 그것을 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{fake.url}"\nmodel = "fake-model:1b"\nretry_wait_seconds = 0\n', encoding="utf-8")
    yield fake
    fake.stop()


@pytest.fixture
def settings(repo, server):
    return load_settings(repo / "configs")


def second_prompt(settings):
    return replace(settings, llm=replace(settings.llm, prompt_version=2))


def files_under(folder: Path) -> dict[str, str]:
    """폴더 안의 모든 파일과 그 내용의 지문."""
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def a_classification(labeler: str, category: str, name: str, reason: str = "이유") -> Classification:
    return Classification(labeler, category, name, Evidence(reason))


# ── 제목 받기 ─────────────────────────────────────────────────────────────────

def test_a_written_title_becomes_one_line():
    assert checked_title("  주요사항보고서\n (유상증자결정)\t ") == "주요사항보고서 (유상증자결정)"


@pytest.mark.parametrize("written", ["", "   ", "\n\t"])
def test_an_empty_title_is_refused(written):
    with pytest.raises(InvalidTitle, match="제목이 비어 있습니다"):
        checked_title(written)


def test_the_longest_title_is_taken_and_one_letter_more_is_refused():
    assert checked_title("가" * MAX_TITLE_CHARS) == "가" * MAX_TITLE_CHARS
    with pytest.raises(InvalidTitle, match=f"제목이 너무 깁니다 \\({MAX_TITLE_CHARS + 1}자\\)"):
        checked_title("가" * (MAX_TITLE_CHARS + 1))


def test_the_length_is_counted_after_the_title_became_one_line():
    assert len(checked_title("가" * MAX_TITLE_CHARS + "   \n")) == MAX_TITLE_CHARS


# ── 도구: 규칙과 LLM이 한 제목을 분류 ─────────────────────────────────────────

def test_both_sides_classify_the_title(settings, server):
    server.chat_replies += [plain("financing")]
    classified = classify_title(settings, RAISE)
    assert classified.title == RAISE
    assert (classified.by_rule.labeler, classified.by_rule.category, classified.by_rule.category_name) == (
        RULE, "financing", "증자·감자·사채")
    assert classified.by_rule.evidence.terms == ("유상증자",) == classified.by_rule.evidence.phrases
    assert classified.by_rule.evidence.reason == "제목에 있는 낱말 \"유상증자\" 때문에 '증자·감자·사채' 범주로 분류했습니다."
    assert (classified.by_llm.labeler, classified.by_llm.category, classified.by_llm.category_name) == (
        LLM_1, "financing", "증자·감자·사채")
    assert classified.by_llm.evidence.reason == "모델이 '증자·감자·사채' 범주를 골랐습니다. 근거와 이유는 받지 않았습니다."
    assert classified.llm_stop_reason is None and classified.sides_agree is True


def test_the_model_is_asked_once_about_that_title_with_the_label_prompt(settings, server):
    server.chat_replies += [plain("contract")]
    classify_title(settings, SUPPLY)
    assert server.steps == ["모델 목록", "모델 내리기", "맨 처음 물음", "물음"]
    asked, = server.chat_bodies
    assert asked["model"] == "fake-model:1b"
    assert SUPPLY in asked["messages"][1]["content"]
    assert asked["format"]["required"] == ["category"]


def test_the_rule_side_is_what_the_rule_file_gives_that_title(settings, server):
    categories = load_categories(settings.categories_file)
    rules = load_rules(settings.rules_file, categories)
    for title in (RAISE, SUPPLY, MEETING):
        server.chat_replies += [plain("other")]
    classifier = open_title_classifier(settings)
    for title in (RAISE, SUPPLY, MEETING):
        match = rules.match(title)
        by_rule = classifier.classify(title).by_rule
        assert (by_rule.category, by_rule.evidence.terms) == (match.category, (match.keyword,) if match.keyword else ())


def test_a_title_without_a_rule_keyword_goes_to_the_fallback_and_says_so(settings, server):
    server.chat_replies += [plain("other")]
    by_rule = classify_title(settings, MEETING).by_rule
    assert (by_rule.category, by_rule.category_name) == ("other", "기타")
    assert by_rule.evidence.reason == "규칙에 적어 둔 낱말이 제목에 하나도 없어서 '기타' 범주로 분류했습니다."


def test_different_categories_are_reported_as_different_and_neither_is_dropped(settings, server):
    server.chat_replies += [plain("legal")]
    classified = classify_title(settings, RAISE)
    assert (classified.by_rule.category, classified.by_llm.category) == ("financing", "legal")
    assert classified.sides_agree is False


def test_the_written_title_is_classified_as_one_line(settings, server):
    server.chat_replies += [plain("financing")]
    classified = classify_title(settings, "  주요사항보고서(유상증자결정) \n")
    assert classified.title == RAISE
    assert RAISE in server.chat_bodies[0]["messages"][1]["content"]
    assert "\n" not in classified.title


def test_an_empty_title_is_refused_before_the_model_is_asked(settings, server):
    classifier = open_title_classifier(settings)
    with pytest.raises(InvalidTitle):
        classifier.classify("   ")
    assert server.chat_bodies == []


# ── 도구: 근거와 이유도 받는 프롬프트 ─────────────────────────────────────────

def test_the_second_prompt_brings_the_evidence_and_the_reason(settings, server):
    server.chat_replies += [explained("financing", "유상증자결정", "돈을 모으기로 했다는 공시입니다.")]
    by_llm = classify_title(second_prompt(settings), RAISE).by_llm
    assert (by_llm.labeler, by_llm.category) == (LLM_2, "financing")
    assert by_llm.evidence == Evidence("돈을 모으기로 했다는 공시입니다.", phrases=("유상증자결정",))
    assert server.chat_bodies[0]["format"]["required"] == ["category", "evidence", "reason"]


def test_evidence_that_is_not_in_the_title_is_left_out_and_said_so(settings, server):
    server.chat_replies += [explained("legal", "소송 제기", "소송에 대한 공시입니다.")]
    by_llm = classify_title(second_prompt(settings), RAISE).by_llm
    assert by_llm.evidence.phrases == ()
    assert by_llm.evidence.notes == ('모델이 근거로 든 말 "소송 제기": 제목에 없어서 뺐습니다.',)


def test_a_reason_that_judges_good_or_bad_is_not_shown(settings, server):
    server.chat_replies += [explained("financing", "유상증자", "주가에 악재입니다.")]
    by_llm = classify_title(second_prompt(settings), RAISE).by_llm
    assert "악재" not in by_llm.evidence.reason
    assert "좋고 나쁨을 단정하는 말이 있어 보이지 않습니다" in by_llm.evidence.reason


# ── 도구: 모델의 답을 읽지 못함 ───────────────────────────────────────────────

@pytest.mark.parametrize("content", ["잘 모르겠습니다", '{"category": "weather"}', "[]"])
def test_an_answer_that_cannot_be_read_is_shown_as_unread_and_not_compared(settings, server, content):
    server.chat_replies += [chat_reply(content)]
    classified = classify_title(settings, RAISE)
    assert (classified.by_llm.category, classified.by_llm.category_name) == (PARSE_FAIL, PARSE_FAIL_NAME)
    assert classified.by_rule.category == "financing"       # 규칙의 분류는 그대로 있다
    assert classified.sides_agree is None and classified.llm_stop_reason is None


# ── 도구: LLM에 묻지 않음, 묻지 못함 ──────────────────────────────────────────

def test_without_the_llm_nothing_is_sent_to_ollama(settings, server):
    classified = classify_title(settings, RAISE, use_llm=False)
    assert classified.by_rule.category == "financing"
    assert (classified.by_llm, classified.llm_stop_reason, classified.sides_agree) == (None, None, None)
    assert server.received == []


def test_without_the_llm_the_prompt_file_is_not_needed(settings, server):
    missing = replace(settings, llm=replace(settings.llm, prompt_version=99))
    assert classify_title(missing, SUPPLY, use_llm=False).by_rule.category == "contract"


def test_ollama_that_is_off_leaves_the_rule_side_and_the_reason(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    classified = classify_title(load_settings(repo / "configs"), RAISE)
    assert classified.by_rule.category == "financing"
    assert classified.by_llm is None and classified.sides_agree is None
    assert "Ollama에 닿지 못했습니다" in classified.llm_stop_reason


def test_a_model_that_is_not_on_ollama_leaves_the_rule_side_and_the_reason(settings, server):
    other = replace(settings, llm=replace(settings.llm, model="other-model:3b"))
    classified = classify_title(other, RAISE)
    assert classified.by_rule.category == "financing" and classified.by_llm is None
    assert classified.llm_stop_reason == "Ollama에 모델이 없습니다: other-model:3b"
    assert server.steps == ["모델 목록"]                     # 없는 모델에는 묻지 않았다


def test_after_a_stop_the_later_titles_are_not_asked_again(settings, server):
    server.chat_replies += [plain("financing")]             # 둘째 제목부터는 답을 준비하지 않았다
    classifier = open_title_classifier(settings)
    first, second, third = (classifier.classify(title) for title in (RAISE, SUPPLY, MEETING))
    assert first.by_llm.category == "financing" and first.llm_stop_reason is None
    assert second.by_llm is None and second.llm_stop_reason
    assert third.by_llm is None and third.llm_stop_reason == second.llm_stop_reason
    assert [second.by_rule.category, third.by_rule.category] == ["contract", "other"]
    asked = [body["messages"][1]["content"] for body in server.chat_bodies]
    assert not any(MEETING in content for content in asked)   # 멈춘 뒤의 제목은 묻지 않았다


def test_one_classifier_asks_each_title_once_and_loads_the_model_once(settings, server):
    server.chat_replies += [plain("financing"), plain("contract")]
    classifier = open_title_classifier(settings)
    assert [classifier.classify(title).by_llm.category for title in (RAISE, SUPPLY)] == ["financing", "contract"]
    assert server.steps == ["모델 목록", "모델 내리기", "맨 처음 물음", "물음", "물음"]


def test_opening_the_classifier_does_not_ask_a_title(settings, server):
    open_title_classifier(settings)
    assert server.steps == ["모델 목록"]


# ── 저장하지 않는다 ───────────────────────────────────────────────────────────

def test_nothing_is_written_anywhere(repo, settings, server):
    server.chat_replies += [plain("financing")]
    before = files_under(repo)
    classify_title(settings, RAISE)
    assert files_under(repo) == before
    assert not (repo / "data").exists()                      # 저장된 자료의 폴더도 만들지 않는다


def test_the_typed_title_does_not_borrow_the_number_of_a_stored_document():
    assert not TYPED_TITLE_ID.startswith(("dart:", "news:"))


# ── 두 쪽을 견줌 ──────────────────────────────────────────────────────────────

def classified_with(by_llm: Classification | None, stop: str | None = None) -> TitleClassified:
    return TitleClassified(RAISE, a_classification(RULE, "financing", "증자·감자·사채"), by_llm, stop)


def test_agreement_is_about_the_category_only():
    same = classified_with(a_classification(LLM_1, "financing", "증자·감자·사채", "다른 이유"))
    assert same.sides_agree is True
    assert agreement_text(same) == "규칙과 LLM의 범주가 같습니다 (증자·감자·사채)"


def test_disagreement_names_both_categories_and_does_not_pick_one():
    differ = classified_with(a_classification(LLM_1, "legal", "소송·제재"))
    assert agreement_text(differ) == ("규칙과 LLM의 범주가 다릅니다 (규칙: 증자·감자·사채, LLM: 소송·제재). "
                                      "어느 쪽이 옳은지는 사람이 봐야 합니다")


@pytest.mark.parametrize("by_llm", [None, a_classification(LLM_1, PARSE_FAIL, PARSE_FAIL_NAME)])
def test_nothing_is_said_about_agreement_when_there_is_no_llm_category(by_llm):
    assert classified_with(by_llm).sides_agree is None
    assert agreement_text(classified_with(by_llm)) is None


# ── 실행 화면에 적는 줄 ───────────────────────────────────────────────────────

def test_the_report_shows_the_title_then_each_side_then_the_comparison():
    by_llm = Classification(LLM_2, "financing", "증자·감자·사채", Evidence("돈을 모읍니다.", phrases=("유상증자결정",)))
    by_rule = Classification(RULE, "financing", "증자·감자·사채",
                             Evidence("낱말 때문입니다.", terms=("유상증자",), phrases=("유상증자",)))
    assert report_lines(TitleClassified(RAISE, by_rule, by_llm, None), asked_llm=True) == [
        f"[제목 분류] 제목: {RAISE}",
        "[제목 분류] 규칙이 붙인 것",
        "  분류: 증자·감자·사채 (financing), 붙인 쪽 rule:v1",
        "  근거 낱말: 유상증자",
        "  근거 문구: 유상증자",
        "  이유: 낱말 때문입니다.",
        "[제목 분류] LLM이 붙인 것",
        "  분류: 증자·감자·사채 (financing), 붙인 쪽 llm:fake-model-1b:p2",
        "  근거 문구: 유상증자결정",
        "  이유: 돈을 모읍니다.",
        "[제목 분류] 규칙과 LLM의 범주가 같습니다 (증자·감자·사채)",
    ]


def test_the_report_without_the_llm_has_only_the_rule_side():
    lines = report_lines(classified_with(None), asked_llm=False)
    assert lines[:2] == [f"[제목 분류] 제목: {RAISE}", "[제목 분류] 규칙이 붙인 것"]
    assert not any("LLM" in line for line in lines)


def test_the_report_says_why_the_llm_could_not_be_asked():
    lines = report_lines(classified_with(None, "Ollama에 닿지 못했습니다"), asked_llm=True)
    assert lines[-1] == "[제목 분류] LLM에 묻지 못함: Ollama에 닿지 못했습니다"
    assert not any("범주가 같습니다" in line or "범주가 다릅니다" in line for line in lines)


def test_the_report_of_an_unread_answer_has_no_comparison_line():
    lines = report_lines(classified_with(a_classification(LLM_1, PARSE_FAIL, PARSE_FAIL_NAME, "읽지 못함")),
                         asked_llm=True)
    assert f"  분류: {PARSE_FAIL_NAME} ({PARSE_FAIL}), 붙인 쪽 {LLM_1}" in lines
    assert lines[-1] == "  이유: 읽지 못함"


# ── 명령 ──────────────────────────────────────────────────────────────────────

def run(*arguments: str) -> int:
    return classify_title_pipeline.main(list(arguments))


def test_the_command_classifies_each_title_and_ends_with_zero(repo, server, capsys):
    server.chat_replies += [plain("financing"), plain("legal")]
    assert run(RAISE, SUPPLY) == CLASSIFIED == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "[제목 분류] 모델 fake-model:1b, 프롬프트 1판"
    assert out.index(f"제목: {RAISE}") < out.index(f"제목: {SUPPLY}")
    assert "[제목 분류] 규칙과 LLM의 범주가 같습니다 (증자·감자·사채)" in out
    assert "규칙과 LLM의 범주가 다릅니다 (규칙: 수주·공급계약, LLM: 소송·제재)" in out
    assert len(server.chat_bodies) == 2


def test_the_command_can_ask_with_another_prompt(repo, server, capsys):
    server.chat_replies += [explained("contract", "공급계약체결", "물건을 대기로 한 계약입니다.")]
    assert run("--prompt", "2", SUPPLY) == CLASSIFIED
    out = capsys.readouterr().out
    assert "[제목 분류] 모델 fake-model:1b, 프롬프트 2판" in out
    assert "  근거 문구: 공급계약체결" in out and "  이유: 물건을 대기로 한 계약입니다." in out
    assert "붙인 쪽 llm:fake-model-1b:p2" in out


def test_rule_only_does_not_touch_ollama_and_shows_no_llm_lines(repo, server, capsys):
    assert run("--rule-only", RAISE, MEETING) == CLASSIFIED
    out = capsys.readouterr().out
    assert server.received == []
    assert "LLM" not in out and "모델" not in out.splitlines()[0]
    assert out.count("[제목 분류] 규칙이 붙인 것") == 2


def test_rule_only_works_without_ollama(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    assert run("--rule-only", SUPPLY) == CLASSIFIED
    assert "  분류: 수주·공급계약 (contract), 붙인 쪽 rule:v1" in capsys.readouterr().out


def test_ollama_that_is_off_ends_with_one_and_still_shows_the_rule_side(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n', encoding="utf-8")
    assert run(RAISE) == ONLY_BY_RULE == 1
    out = capsys.readouterr().out
    assert "  분류: 증자·감자·사채 (financing), 붙인 쪽 rule:v1" in out
    assert "[제목 분류] LLM에 묻지 못함: Ollama에 닿지 못했습니다" in out
    assert "LLM이 붙인 것" not in out


def test_a_stop_in_the_middle_ends_with_one(repo, server, capsys):
    server.chat_replies += [plain("financing")]
    assert run(RAISE, SUPPLY) == ONLY_BY_RULE
    out = capsys.readouterr().out
    assert out.count("LLM이 붙인 것") == 1 and out.count("LLM에 묻지 못함") == 1


@pytest.mark.parametrize("arguments, reason", [
    (["   "], "제목이 비어 있습니다"),
    ([RAISE, ""], "제목이 비어 있습니다"),
    (["가" * (MAX_TITLE_CHARS + 1)], "제목이 너무 깁니다"),
    (["--prompt", "99", RAISE], "프롬프트 파일이 없습니다"),
    (["--prompt", "0", RAISE], "llm.prompt_version"),
])
def test_a_run_that_cannot_start_says_why_and_asks_nothing(repo, server, capsys, arguments, reason):
    assert run(*arguments) == CANNOT_RUN == 2
    out = capsys.readouterr().out
    assert "[제목 분류] 실행할 수 없음" in out and reason in out
    assert "규칙이 붙인 것" not in out                       # 하나라도 잘못이면 아무것도 분류하지 않는다
    assert server.chat_bodies == []


@pytest.mark.parametrize("file_name", ["categories.toml", "label_rules.toml"])
def test_a_settings_file_with_the_wrong_content_is_reported(repo, server, capsys, file_name):
    (repo / "configs" / file_name).write_text("version = 1\n", encoding="utf-8")   # 있어야 할 항목이 없다
    assert run("--rule-only", RAISE) == CANNOT_RUN
    out = capsys.readouterr().out
    assert "[제목 분류] 실행할 수 없음" in out and "규칙이 붙인 것" not in out


def test_the_command_needs_at_least_one_title(repo):
    with pytest.raises(SystemExit):
        run()


def test_the_command_writes_nothing(repo, server, capsys):
    server.chat_replies += [plain("financing")]
    before = files_under(repo)
    assert run(RAISE) == CLASSIFIED
    assert files_under(repo) == before and not (repo / "data").exists()


def test_the_command_runs_as_a_program_and_prints_korean(repo, server):
    server.chat_replies += [plain("financing")]
    environment = {**os.environ, "PYTHONIOENCODING": "cp949"}
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.classify_title", RAISE],
                          capture_output=True, env=environment, cwd=repo, timeout=60)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "[제목 분류] 규칙과 LLM의 범주가 같습니다 (증자·감자·사채)" in done.stdout.decode("utf-8")
