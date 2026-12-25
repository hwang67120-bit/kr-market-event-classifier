import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest
from fake_llm_server import CONFIRM_MODEL, MODEL, FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.document import Document, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.themes import CONFIRMED, REJECTED, UNREAD_VERDICT
from kmec.pipelines import confirm_theme
from kmec.pipelines.confirm_theme import RUN_KIND, run_theme_confirming
from kmec.pipelines.label_llm import STOPS
from kmec.pipelines.label_theme import run_theme_labeling
from kmec.pipelines.theme_ask import read_theme_choices
from kmec.store.db import add_document, connect
from kmec.store.runs import last_run
from kmec.store.theme_confirmations import get_theme_confirmation
from kmec.store.theme_labels import get_theme_label

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAPS_NUMBER = 9
LABELER, CONFIRMER = "llm:fake-model-1b:p1", "llm:fake-confirmer-1b:p1"

# 아래 테마, 회사, 제목은 모두 시험용으로 지어낸 것이다.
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
ROOF, BLADE, SNACK = "가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공", "가나다, 신제품 과자 출시"
FIRST_DAY = date(2026, 1, 2)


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
    """가짜 Ollama를 띄우고, 임시 저장소의 설정이 그것을 보게 한다."""
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(fake.settings_text(), encoding="utf-8")
    yield fake
    fake.stop()


def settings_of(repo):
    return load_settings(repo / "configs")


def news(*titles: str) -> list[Document]:
    """제목마다 뉴스 한 건. 뒤에 적은 제목일수록 날짜가 늦다."""
    return [Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001",
                     f"회사{number}", title, FIRST_DAY + timedelta(days=number))
            for number, title in enumerate(titles)]


def store_labeled(repo, server, labeled: dict[str, str]) -> list[Document]:
    """제목 → 칸. 뉴스를 넣고, 칸을 고르는 모델이 그 칸들을 고른 것으로 꾸며 테마 라벨을 붙인다.

    붙이면서 Ollama가 받은 것은 지운다. 그 뒤에 테마 확인이 무엇을 물었는지만 보기 위해서다.
    """
    documents = news(*labeled)
    conn = connect(settings_of(repo).db_file)
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()
    server.chat_replies += replies(*labeled.values())
    result = run_theme_labeling(settings_of(repo), traps_number=TRAPS_NUMBER)
    assert result.stop_reason is None and result.counts["labeled"] == len(labeled)
    server.received.clear()
    return documents


def confirm(repo, **options):
    return run_theme_confirming(settings_of(repo), traps_number=TRAPS_NUMBER, **options)


def stored_verdicts(repo, documents) -> list[str | None]:
    """문서마다 지금 설정(같은 묶음, 같은 라벨러, 같은 확인하는 모델)으로 남은 결과. 없으면 None."""
    theme_group = read_theme_choices(settings_of(repo), TRAPS_NUMBER).theme_group
    conn = connect(settings_of(repo).db_file)
    try:
        found = [get_theme_confirmation(conn, document.doc_id, theme_group, LABELER, CONFIRMER)
                 for document in documents]
    finally:
        conn.close()
    return [confirmation.verdict if confirmation else None for confirmation in found]


def asked(server) -> list[str]:
    """LLM에 물은 것들 (차례대로)."""
    return [body["messages"][1]["content"] for body in server.chat_bodies]


# ── 확인하기 ──────────────────────────────────────────────────────────────────

def test_news_in_theme_buckets_get_the_verdict_of_the_confirming_model(repo, server):
    stored = store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람", SNACK: "관계없음"})
    server.chat_replies += replies("예", "아니오")
    result = confirm(repo)
    assert result.stop_reason is None
    assert (result.labeler, result.confirmer, result.themes) == (LABELER, CONFIRMER, ("햇빛", "바람"))
    assert stored_verdicts(repo, stored) == [CONFIRMED, REJECTED, None]       # "관계없음"으로 간 것은 묻지 않는다
    counts = result.counts
    assert (counts["asked"], counts[CONFIRMED], counts[REJECTED], counts[UNREAD_VERDICT]) == (2, 1, 1, 0)
    assert counts["remaining"] == 0
    assert counts["by_bucket"] == {"햇빛": {CONFIRMED: 1}, "바람": {REJECTED: 1}}


def test_each_news_is_asked_about_the_theme_of_its_own_bucket_on_the_confirming_model(repo, server):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예", "예")
    confirm(repo)
    assert asked(server) == [f"제목: {ROOF}", f"제목: {BLADE}"]               # 오래된 뉴스부터 한 번씩
    sun, wind = server.chat_bodies
    assert sun["model"] == wind["model"] == CONFIRM_MODEL != MODEL
    assert '"햇빛" 테마의 기사인지' in sun["messages"][0]["content"]
    assert '"바람" 테마의 기사인지' in wind["messages"][0]["content"]
    assert sun["format"]["properties"]["answer"]["enum"] == ["예", "아니오"]
    assert server.steps[:4] == ["모델 목록", "모델 목록", "모델 내리기", "맨 처음 물음"]   # 실행 한 번의 시작


def test_the_theme_label_stays_whatever_the_verdict(repo, server):
    stored = store_labeled(repo, server, {ROOF: "햇빛"})
    server.chat_replies += replies("아니오")
    confirm(repo)
    theme_group = read_theme_choices(settings_of(repo), TRAPS_NUMBER).theme_group
    conn = connect(settings_of(repo).db_file)
    label = get_theme_label(conn, stored[0].doc_id, theme_group, LABELER)
    conn.close()
    assert label.bucket == "햇빛"                                             # 걸러져도 지우거나 고치지 않는다


def test_an_answer_that_is_neither_yes_nor_no_is_kept_as_unread(repo, server):
    stored = store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += [chat_reply("글쎄요"), *replies("예")]
    result = confirm(repo)
    assert stored_verdicts(repo, stored) == [UNREAD_VERDICT, CONFIRMED]
    assert (result.counts["asked"], result.counts[UNREAD_VERDICT]) == (2, 1)


def test_with_nothing_in_a_theme_bucket_nothing_is_asked(repo, server):
    store_labeled(repo, server, {SNACK: "관계없음"})
    result = confirm(repo)
    assert (result.counts["asked"], result.counts["remaining"], result.counts["by_bucket"]) == (0, 0, {})
    assert asked(server) == []


# ── 이어서 하기 ───────────────────────────────────────────────────────────────

def test_a_second_run_asks_nothing(repo, server):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예", "아니오")
    confirm(repo)
    asked_before = len(server.chat_bodies)
    result = confirm(repo)
    assert len(server.chat_bodies) == asked_before
    assert (result.counts["asked"], result.counts["remaining"]) == (0, 0)
    assert result.counts["by_bucket"] == {"햇빛": {CONFIRMED: 1}, "바람": {REJECTED: 1}}   # 지금까지 낸 것을 센다


def test_a_limit_confirms_only_that_many_and_the_next_run_does_the_rest(repo, server):
    stored = store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예", "아니오")
    first = confirm(repo, limit=1)
    assert (first.counts["asked"], first.counts["remaining"]) == (1, 1)
    assert stored_verdicts(repo, stored) == [CONFIRMED, None]
    second = confirm(repo)
    assert (second.counts["asked"], second.counts["remaining"]) == (1, 0)
    assert stored_verdicts(repo, stored) == [CONFIRMED, REJECTED]


def test_a_stop_keeps_what_was_confirmed_and_the_next_run_goes_on(repo, server):
    stored = store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예")                                     # 둘째 뉴스의 답은 준비하지 않았다
    stopped = confirm(repo)
    assert "답을 받지 못했습니다" in stopped.stop_reason and stopped.counts["asked"] == 1
    assert stored_verdicts(repo, stored) == [CONFIRMED, None]
    server.chat_replies += replies("아니오")
    again = confirm(repo)
    assert again.stop_reason is None and again.counts["asked"] == 1
    assert stored_verdicts(repo, stored) == [CONFIRMED, REJECTED]


# ── 조건이 바뀌면 새로 확인한다 ───────────────────────────────────────────────

def test_another_confirming_model_asks_again_and_keeps_the_old_verdicts(repo, server):
    stored = store_labeled(repo, server, {ROOF: "햇빛"})
    server.chat_replies += replies("예", "아니오")
    confirm(repo)
    server.models.append({"name": "other-confirmer:2b", "digest": "sha256:other-digest"})
    local = repo / "configs" / "local.toml"
    local.write_text(local.read_text(encoding="utf-8").replace(CONFIRM_MODEL, "other-confirmer:2b"), encoding="utf-8")
    result = confirm(repo)
    assert result.confirmer == "llm:other-confirmer-2b:p1" and result.counts["asked"] == 1
    assert result.counts["by_bucket"] == {"햇빛": {REJECTED: 1}}
    assert asked(server) == [f"제목: {ROOF}"] * 2
    assert stored_verdicts(repo, stored) == [CONFIRMED]                       # 예전 확인하는 모델의 결과는 남는다


def test_labels_of_another_labeling_model_are_not_confirmed_under_this_one(repo, server):
    store_labeled(repo, server, {ROOF: "햇빛"})
    server.models.append({"name": "other-model:2b", "digest": "sha256:other-digest"})
    (repo / "configs" / "local.toml").write_text(server.settings_text("other-model:2b"), encoding="utf-8")
    result = confirm(repo)                                                    # 새 라벨러는 아직 아무것도 붙이지 않았다
    assert result.labeler == "llm:other-model-2b:p1" and result.counts["asked"] == 0
    assert asked(server) == []


# ── 실행 기록 ─────────────────────────────────────────────────────────────────

def test_the_run_record_holds_the_conditions_and_counts(repo, server):
    store_labeled(repo, server, {ROOF: "햇빛"})
    server.chat_replies += replies("예")
    result = confirm(repo, limit=5)
    conn = connect(settings_of(repo).db_file)
    run = last_run(conn, RUN_KIND)
    conn.close()
    assert run["status"] == "ok"
    config = run["config"]
    assert (config["source"], config["labeler"], config["confirmer"]) == ("news", LABELER, CONFIRMER)
    assert (config["model"], config["yes_no_prompt_version"], config["limit"]) == (CONFIRM_MODEL, 1, 5)
    assert len(config["theme_group"]) == 12 and len(config["yes_no_prompt_fingerprint"]) == 12
    assert config["first_question"] == settings_of(repo).llm.first_question
    assert run["counts"]["asked"] == result.counts["asked"] == 1
    assert run["counts"]["model_digest"] == "sha256:fake-confirmer-digest"


def test_a_stopped_run_is_recorded_as_failed_with_its_counts(repo, server):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예")
    confirm(repo)
    conn = connect(settings_of(repo).db_file)
    run = last_run(conn, RUN_KIND)
    conn.close()
    assert run["status"] == "failed" and run["counts"]["asked"] == 1


# ── 시작하지 못할 때 ──────────────────────────────────────────────────────────

def test_a_server_that_is_off_stops_before_anything_is_made(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    with pytest.raises(STOPS, match="Ollama에 닿지 못했습니다"):
        confirm(repo)
    assert not (repo / "data").exists()


def test_a_confirming_model_that_is_not_on_the_server_stops_it(repo, server):
    server.models[:] = [model for model in server.models if model["name"] == MODEL]
    with pytest.raises(STOPS, match=f"Ollama에 모델이 없습니다: {CONFIRM_MODEL}"):
        confirm(repo)


# ── 명령 ──────────────────────────────────────────────────────────────────────

def command(*arguments: str) -> int:
    return confirm_theme.main(["--traps", str(TRAPS_NUMBER), *arguments])


def test_the_command_prints_what_it_confirmed(repo, server, capsys):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람", SNACK: "햇빛"})
    server.chat_replies += [*replies("예", "아니오"), chat_reply("글쎄요")]
    assert command() == 0
    out = capsys.readouterr().out
    assert f"[테마 확인] 확인한 쪽 {CONFIRMER}, 확인을 받는 라벨러 {LABELER}, 출처 news\n" in out
    assert "[테마 확인] 이번에 물은 것 3건 (확인됨 1건, 걸러짐 1건, 답을 읽지 못함 1건), 아직 묻지 않은 것 0건\n" in out
    assert ("[테마 확인]   햇빛: 확인됨 1건, 걸러짐 0건, 답을 읽지 못함 1건\n"
            "[테마 확인]   바람: 확인됨 0건, 걸러짐 1건, 답을 읽지 못함 0건\n") in out


def test_the_command_takes_a_limit(repo, server, capsys):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예")
    assert command("--limit", "1") == 0
    assert "이번에 물은 것 1건 (확인됨 1건, 걸러짐 0건, 답을 읽지 못함 0건), 아직 묻지 않은 것 1건" in capsys.readouterr().out


def test_the_command_refuses_a_limit_below_one(repo, server):
    with pytest.raises(SystemExit):
        command("--limit", "0")
    assert server.received == []


def test_the_command_says_when_it_stopped_midway(repo, server, capsys):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람"})
    server.chat_replies += replies("예")
    assert command() == 1
    out = capsys.readouterr().out
    assert "[테마 확인] 멈춤: " in out and "[테마 확인] 멈추기 전에 물어서 저장한 것 1건\n" in out


def test_the_command_says_why_it_could_not_start(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    assert command() == 2
    assert "[테마 확인] 시작하지 못함: Ollama에 닿지 못했습니다" in capsys.readouterr().out


def test_the_command_says_when_the_trap_file_is_missing(repo, server, capsys):
    assert confirm_theme.main(["--traps", "7"]) == 2
    out = capsys.readouterr().out
    assert "[테마 확인] 실행할 수 없음" in out and "그 번호의 테마 함정 파일이 없습니다" in out
    assert server.received == []


# ── 명령: 걸러진 뉴스 보기 ────────────────────────────────────────────────────

def test_the_rejected_news_are_listed_newest_first_without_asking_the_model(repo, server, capsys):
    store_labeled(repo, server, {ROOF: "햇빛", BLADE: "바람", SNACK: "햇빛"})
    server.chat_replies += replies("아니오", "예", "아니오")
    confirm(repo)
    server.received.clear()
    assert command("--rejected") == 0
    out = capsys.readouterr().out
    assert f"[테마 확인] 확인한 쪽 {CONFIRMER}, 확인을 받는 라벨러 {LABELER}: 걸러진 뉴스 2건\n" in out
    assert out.index(f"[햇빛] 2026-01-04 회사2 | {SNACK}") < out.index(f"[햇빛] 2026-01-02 회사0 | {ROOF}")
    assert BLADE not in out                                                   # 확인된 뉴스는 적지 않는다
    assert server.received == []


def test_listing_rejected_news_without_a_database_makes_none(repo, server, capsys):
    assert command("--rejected") == 0
    assert "걸러진 뉴스 0건" in capsys.readouterr().out
    assert not (repo / "data").exists() and server.received == []
