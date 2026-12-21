import io
import json
import shutil
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.settings import load_settings
from kmec.label.theme_llm import UNREADABLE
from kmec.pipelines import theme_ask
from kmec.pipelines.label_llm import STOPS
from kmec.pipelines.theme_ask import (
    ask_titles,
    configured_confirmer,
    configured_labeler,
    one_line,
    open_confirmer,
    read_theme_choices,
    typed_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAPS_NUMBER = 9

# 아래 칸과 제목은 모두 시험용으로 지어낸 것이다.
TRAP_FILE_TEXT = '''
target = "햇빛"
target_words = ["햇빛"]

[[themes]]
name = "햇빛"
description = "햇빛으로 전기를 만드는 일"

[[themes]]
name = "바람"
description = "바람으로 전기를 만드는 일"

[[groups]]
kind = "이름이 든 제목"
expect = "keep"
titles = ["가나다, 햇빛 발전소 준공"]
'''
ROOF = "지붕 위 판으로 전기 만든다"
BLADE = "라마바, 바람 발전기 수출"


def replies(*answers: str) -> list:
    """모델이 그 답들을 차례로 고른 것처럼 꾸민 응답."""
    return [chat_reply(json.dumps({"answer": answer}, ensure_ascii=False)) for answer in answers]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에, 시험용 테마 함정 한 벌을 넣는다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    (tmp_path / "repo" / "configs" / f"theme_traps_{TRAPS_NUMBER}.toml").write_text(
        TRAP_FILE_TEXT, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    """가짜 LLM 서버를 띄우고, 임시 저장소의 설정이 그 서버를 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{fake.url}"\nmodel = "fake-model:1b"\n', encoding="utf-8")
    yield fake
    fake.stop()


def ask_about(*arguments: str) -> int:
    return theme_ask.main(["--traps", str(TRAPS_NUMBER), *arguments])


# ── 제목 받기 ─────────────────────────────────────────────────────────────────

def test_a_title_becomes_one_line():
    assert one_line("  가나다,\n 햇빛   발전소 \t준공 ") == "가나다, 햇빛 발전소 준공"
    assert one_line(" \n ") == ""


def test_typed_lines_end_at_a_blank_line(capsys):
    typed = io.StringIO(f" {ROOF} \n{BLADE}\n\n읽지 않는 줄\n")
    assert list(typed_lines(typed.readline)) == [ROOF, BLADE]
    assert capsys.readouterr().out.count("제목> ") == 3          # 제목 둘과 빈 줄 앞에 한 번씩


def test_typed_lines_can_show_another_mark(capsys):
    assert list(typed_lines(io.StringIO(f"{ROOF}\n").readline, "말> ")) == [ROOF]
    assert capsys.readouterr().out.count("말> ") == 2


def test_typed_lines_end_when_nothing_more_comes():
    assert list(typed_lines(io.StringIO(f"{ROOF}\n").readline)) == [ROOF]


# ── 묻기 ──────────────────────────────────────────────────────────────────────

def test_each_title_is_asked_once_and_its_bucket_is_printed(repo, server, capsys):
    server.chat_replies += replies("햇빛", "바람")
    assert ask_about(ROOF, BLADE) == 0
    out = capsys.readouterr().out
    assert '[칸 묻기] 모델 fake-model:1b, 칸 고르기 프롬프트 1판, 찾는 테마 "햇빛"' in out
    assert "[칸 묻기] 고를 수 있는 칸 (theme_traps_9.toml): 햇빛, 바람, 관계없음" in out
    assert f"[칸 묻기] {ROOF} → 햇빛 (남음)\n" in out
    assert f"[칸 묻기] {BLADE} → 바람 (걸러짐)\n" in out

    sent = server.chat_bodies
    assert [body["messages"][1]["content"] for body in sent] == [f"제목: {ROOF}", f"제목: {BLADE}"]
    assert server.steps == ["모델 목록", "모델 내리기", "맨 처음 물음", "물음", "물음"]
    assert "- 햇빛: 햇빛으로 전기를 만드는 일\n- 바람: 바람으로 전기를 만드는 일\n- 관계없음:" in (
        sent[0]["messages"][0]["content"])
    assert sent[0]["format"]["properties"]["answer"]["enum"] == ["햇빛", "바람", "관계없음"]
    assert not (repo / "results").exists() and not (repo / "data").exists()   # 아무것도 적어 두지 않는다


def test_another_target_changes_what_stays(repo, server, capsys):
    server.chat_replies += replies("햇빛", "바람")
    assert ask_about("--target", "바람", ROOF, BLADE) == 0
    out = capsys.readouterr().out
    assert '찾는 테마 "바람"' in out
    assert f"{ROOF} → 햇빛 (걸러짐)" in out and f"{BLADE} → 바람 (남음)" in out


def test_an_unreadable_answer_is_shown_and_does_not_stay(repo, server, capsys):
    server.chat_replies += [chat_reply("칸을 모르겠습니다")]
    assert ask_about(ROOF) == 0
    assert f"{ROOF} → {UNREADABLE} (걸러짐)" in capsys.readouterr().out


def test_comparing_also_asks_yes_or_no_and_marks_different_answers(repo, server, capsys):
    server.chat_replies += replies("햇빛", "예", "관계없음", "예", "바람", "아니오")
    assert ask_about("--compare", ROOF, "햇빛 좋은 날 나들이 인파", BLADE) == 0
    out = capsys.readouterr().out
    assert f"{ROOF} → 햇빛 (남음) | LLM 예/아니오: 예 (남음)\n" in out
    assert "햇빛 좋은 날 나들이 인파 → 관계없음 (걸러짐) | LLM 예/아니오: 예 (남음) | 두 방식의 답이 다름\n" in out
    assert f"{BLADE} → 바람 (걸러짐) | LLM 예/아니오: 아니오 (걸러짐)\n" in out

    sent = server.chat_bodies
    assert len(sent) == 2 * 3
    assert sent[1]["format"]["properties"]["answer"]["enum"] == ["예", "아니오"]
    assert '"햇빛" 테마의 기사인지' in sent[1]["messages"][0]["content"]
    assert sent[1]["messages"][1]["content"] == f"제목: {ROOF}"


def test_without_titles_they_are_read_line_by_line(repo, server, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{ROOF}\n\n{BLADE}\n"))
    server.chat_replies += replies("햇빛")
    assert ask_about() == 0
    out = capsys.readouterr().out
    assert f"제목> [칸 묻기] {ROOF} → 햇빛 (남음)" in out
    assert len(server.chat_bodies) == 1                           # 빈 줄 뒤의 제목은 묻지 않는다


def test_another_model_can_be_named_on_the_command_line(repo, server, capsys):
    assert ask_about("--model", "other-model:3b", ROOF) == 2
    assert "묻지 못함: LLM 서버에 모델이 없습니다: other-model:3b" in capsys.readouterr().out
    assert server.chat_bodies == []


def test_a_server_that_is_off_means_not_asked(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    assert ask_about(ROOF) == 2
    assert "묻지 못함: LLM 서버에 닿지 못했습니다" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, reason", [
    (["--traps", "7", ROOF], "그 번호의 테마 함정 파일이 없습니다"),
    (["--traps", str(TRAPS_NUMBER), "--target", "물결", ROOF], "그 이름의 칸이 없습니다: 물결 (있는 칸: 햇빛, 바람)"),
])
def test_a_run_that_cannot_start_says_why(repo, server, capsys, arguments, reason):
    assert theme_ask.main(arguments) == 2
    out = capsys.readouterr().out
    assert "실행할 수 없음" in out and reason in out
    assert server.received == []


def test_a_broken_trap_file_is_reported_without_asking(repo, server, capsys):
    (repo / "configs" / f"theme_traps_{TRAPS_NUMBER}.toml").write_text(
        TRAP_FILE_TEXT.replace('expect = "keep"', 'expect = "maybe"'), encoding="utf-8")
    assert ask_about(ROOF) == 2
    assert "[칸 묻기] 실행할 수 없음" in capsys.readouterr().out
    assert server.received == []


# ── 실행 화면이 쓰는 것 ───────────────────────────────────────────────────────

def test_the_choices_are_read_without_asking_the_model(repo, server):
    choices = read_theme_choices(load_settings(repo / "configs"), TRAPS_NUMBER)
    assert choices.traps_file == "theme_traps_9.toml" and choices.default_target == "햇빛"
    assert choices.themes == ("햇빛", "바람") and choices.buckets == ("햇빛", "바람", "관계없음")
    assert len(choices.theme_group) == 12
    assert server.received == []


# ── 테마 확인을 하는 것 ───────────────────────────────────────────────────────

def test_the_confirmer_is_opened_on_the_confirming_model_with_the_yes_no_prompt(repo, server):
    with open(repo / "configs" / "local.toml", "a", encoding="utf-8") as local:
        local.write('\n[theme]\nconfirm_model = "fake-confirmer:1b"\n')
    settings = load_settings(repo / "configs")
    confirmer = open_confirmer(settings, traps_number=TRAPS_NUMBER)
    assert confirmer.client.model == "fake-confirmer:1b" and confirmer.name == "llm:fake-confirmer-1b:p1"
    assert confirmer.name == configured_confirmer(settings)
    assert confirmer.theme_group == read_theme_choices(settings, TRAPS_NUMBER).theme_group
    assert tuple(confirmer.questions) == ("햇빛", "바람")
    assert server.steps == ["모델 목록"]                           # 모델이 있는지만 봤다. 아직 묻지 않았다


def test_opening_the_confirmer_stops_when_the_confirming_model_is_not_on_the_server(repo, server):
    with pytest.raises(STOPS, match="LLM 서버에 모델이 없습니다: qwen2.5:latest"):   # base.toml 에 적힌 모델
        open_confirmer(load_settings(repo / "configs"), traps_number=TRAPS_NUMBER)


def test_the_configured_names_are_known_without_asking_the_server(repo, server):
    settings = load_settings(repo / "configs")
    assert configured_labeler(settings) == "llm:fake-model-1b:p1"
    assert configured_confirmer(settings) == "llm:qwen2.5-latest:p1"
    assert server.received == []


def test_asking_many_titles_returns_every_answer(repo, server):
    server.chat_replies += replies("햇빛", "예", "바람", "예")
    result = ask_titles(load_settings(repo / "configs"), [ROOF, BLADE], compare=True, traps_number=TRAPS_NUMBER)
    assert (result.model, result.target, result.stop_reason) == ("fake-model:1b", "햇빛", None)
    roof, blade = result.answers
    assert (roof.bucket, roof.kept, roof.yes_no, roof.kept_by_yes_no, roof.methods_differ) == (
        "햇빛", True, "예", True, False)
    assert (blade.bucket, blade.kept, blade.kept_by_yes_no, blade.methods_differ) == ("바람", False, True, True)


def test_without_comparing_there_is_no_yes_or_no_answer(repo, server):
    server.chat_replies += replies("햇빛")
    answer, = ask_titles(load_settings(repo / "configs"), [ROOF], traps_number=TRAPS_NUMBER).answers
    assert (answer.yes_no, answer.kept_by_yes_no, answer.methods_differ) == (None, None, False)


def test_a_stop_in_the_middle_keeps_the_answers_so_far(repo, server):
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{server.url}"\nmodel = "fake-model:1b"\nretry_wait_seconds = 0\n', encoding="utf-8")
    server.chat_replies += replies("햇빛")                        # 둘째 제목의 답은 준비하지 않았다
    result = ask_titles(load_settings(repo / "configs"), [ROOF, BLADE], target="바람", traps_number=TRAPS_NUMBER)
    assert [answer.title for answer in result.answers] == [ROOF]
    assert result.stop_reason and result.target == "바람"
