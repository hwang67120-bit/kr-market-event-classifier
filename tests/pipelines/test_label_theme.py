import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.document import Document, dart_doc_id, news_doc_id
from kmec.domain.settings import load_settings
from kmec.domain.themes import UNREAD_BUCKET, ThemeLabel
from kmec.pipelines import label_theme
from kmec.pipelines.label_llm import STOPS
from kmec.pipelines.label_theme import RUN_KIND, run_theme_labeling
from kmec.pipelines.theme_ask import open_asker
from kmec.store.db import add_document, connect
from kmec.store.runs import last_run
from kmec.store.theme_labels import get_theme_label

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAPS_NUMBER = 9
LABELER = "llm:fake-model-1b:p1"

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
    """가짜 LLM 서버를 띄우고, 임시 저장소의 설정이 그 서버를 보게 한다."""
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


def store(repo, documents) -> None:
    conn = connect(settings_of(repo).db_file)
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()


def label(repo, **options):
    return run_theme_labeling(settings_of(repo), traps_number=TRAPS_NUMBER, **options)


def stored_buckets(repo, documents) -> list[str | None]:
    """문서마다 지금 조건(같은 묶음, 같은 라벨러)으로 붙어 있는 칸. 없으면 None."""
    theme_group = open_asker(settings_of(repo), traps_number=TRAPS_NUMBER).theme_group
    conn = connect(settings_of(repo).db_file)
    try:
        found = [get_theme_label(conn, document.doc_id, theme_group, LABELER) for document in documents]
    finally:
        conn.close()
    return [theme_label.bucket if theme_label else None for theme_label in found]


def asked(server) -> list[str]:
    """LLM에 물은 것들 (차례대로)."""
    return [body["messages"][1]["content"] for body in server.chat_bodies]


# ── 붙이기 ────────────────────────────────────────────────────────────────────

def test_every_stored_news_gets_the_bucket_the_model_chose(repo, server):
    stored = news(ROOF, BLADE, SNACK)
    store(repo, stored)
    server.chat_replies += replies("햇빛", "바람", "관계없음")
    result = label(repo)
    assert result.stop_reason is None and result.labeler == LABELER
    assert result.traps_file == f"theme_traps_{TRAPS_NUMBER}.toml"
    assert stored_buckets(repo, stored) == ["햇빛", "바람", "관계없음"]
    counts = result.counts
    assert (counts["labeled"], counts["parse_fail"], counts["remaining"]) == (3, 0, 0)
    assert counts["by_bucket"] == {"햇빛": 1, "바람": 1, "관계없음": 1, UNREAD_BUCKET: 0}
    assert list(counts["by_bucket"]) == ["햇빛", "바람", "관계없음", UNREAD_BUCKET]      # 묶음의 칸 순서대로


def test_news_are_asked_once_each_oldest_first_with_the_bucket_question(repo, server):
    store(repo, news(ROOF, BLADE, SNACK))
    server.chat_replies += replies("관계없음", "관계없음", "관계없음")
    label(repo)
    assert asked(server) == [f"제목: {ROOF}", f"제목: {BLADE}", f"제목: {SNACK}"]
    instruction = server.chat_bodies[0]["messages"][0]["content"]
    assert "- 햇빛: 햇빛으로 전기를 만드는 일" in instruction and "- 관계없음:" in instruction
    assert server.steps[:4] == ["모델 목록", "모델 목록", "모델 내리기", "맨 처음 물음"]   # 실행 한 번의 시작


def test_filings_get_no_theme_label(repo, server):
    filing = Document(dart_doc_id("20260102000001"), "dart", "000001", "가나다", "햇빛 발전 설비 공급계약 체결",
                      FIRST_DAY)
    store(repo, [filing])
    result = label(repo)
    assert (result.counts["labeled"], result.counts["remaining"]) == (0, 0)
    assert asked(server) == [] and stored_buckets(repo, [filing]) == [None]


def test_an_answer_that_is_no_bucket_is_kept_as_unread(repo, server):
    stored = news(ROOF, BLADE)
    store(repo, stored)
    server.chat_replies += [chat_reply("칸을 모르겠습니다"), *replies("바람")]
    result = label(repo)
    assert stored_buckets(repo, stored) == [UNREAD_BUCKET, "바람"]          # 버리지 않고 적어 둔다
    assert (result.counts["labeled"], result.counts["parse_fail"]) == (2, 1)
    assert result.counts["by_bucket"][UNREAD_BUCKET] == 1


# ── 이어서 하기 ───────────────────────────────────────────────────────────────

def test_a_second_run_asks_nothing(repo, server):
    store(repo, news(ROOF, BLADE))
    server.chat_replies += replies("햇빛", "바람")
    label(repo)
    asked_before = len(server.chat_bodies)
    result = label(repo)
    assert len(server.chat_bodies) == asked_before
    assert (result.counts["labeled"], result.counts["remaining"]) == (0, 0)
    assert result.counts["by_bucket"]["햇빛"] == 1                        # 지금까지 붙인 것을 센다


def test_a_limit_labels_only_that_many_and_the_next_run_does_the_rest(repo, server):
    stored = news(ROOF, BLADE, SNACK)
    store(repo, stored)
    server.chat_replies += replies("햇빛", "바람", "관계없음")
    first = label(repo, limit=2)
    assert (first.counts["labeled"], first.counts["remaining"]) == (2, 1)
    assert stored_buckets(repo, stored) == ["햇빛", "바람", None]
    second = label(repo)
    assert (second.counts["labeled"], second.counts["remaining"]) == (1, 0)
    assert asked(server) == [f"제목: {ROOF}", f"제목: {BLADE}", f"제목: {SNACK}"]


def test_news_stored_later_are_the_only_ones_asked_next_time(repo, server):
    old, new = news(ROOF, BLADE)
    store(repo, [old])
    server.chat_replies += replies("햇빛", "바람")
    label(repo)
    store(repo, [new])
    label(repo)
    assert asked(server) == [f"제목: {ROOF}", f"제목: {BLADE}"]


def test_a_stop_keeps_what_was_labeled_and_the_next_run_goes_on(repo, server):
    stored = news(ROOF, BLADE, SNACK)
    store(repo, stored)
    server.chat_replies += replies("햇빛", "바람")                         # 셋째 제목의 답은 준비하지 않았다
    stopped = label(repo)
    assert "답을 받지 못했습니다" in stopped.stop_reason and stopped.counts["labeled"] == 2
    assert stored_buckets(repo, stored) == ["햇빛", "바람", None]
    server.chat_replies += replies("관계없음")
    again = label(repo)
    assert again.stop_reason is None and again.counts["labeled"] == 1
    assert stored_buckets(repo, stored) == ["햇빛", "바람", "관계없음"]


# ── 조건이 바뀌면 새로 붙인다 ─────────────────────────────────────────────────

def change_trap_file(repo, old: str, new: str) -> None:
    trap_file = repo / "configs" / f"theme_traps_{TRAPS_NUMBER}.toml"
    text = trap_file.read_text(encoding="utf-8")
    assert old in text
    trap_file.write_text(text.replace(old, new), encoding="utf-8")


@pytest.mark.parametrize("old, new", [
    ('name = "바람"', 'name = "센 바람"'),                                # 칸의 이름이 바뀜
    ("바람으로 전기를 만드는 일", "바람개비를 만드는 일"),                  # 칸의 설명이 바뀜
])
def test_changed_buckets_make_every_news_be_asked_again(repo, server, old, new):
    stored = news(ROOF)
    store(repo, stored)
    server.chat_replies += replies("햇빛", "관계없음")
    before = label(repo)
    change_trap_file(repo, old, new)
    after = label(repo)
    assert after.theme_group != before.theme_group and after.counts["labeled"] == 1
    assert asked(server) == [f"제목: {ROOF}"] * 2
    assert stored_buckets(repo, stored) == ["관계없음"]
    conn = connect(settings_of(repo).db_file)
    old_label = get_theme_label(conn, stored[0].doc_id, before.theme_group, LABELER)
    conn.close()
    assert old_label == ThemeLabel(stored[0].doc_id, before.theme_group, LABELER, "햇빛")   # 예전 것은 남는다


def test_another_model_is_another_labeler_and_asks_again(repo, server):
    store(repo, news(ROOF))
    server.chat_replies += replies("햇빛", "바람")
    label(repo)
    server.models.append({"name": "other-model:2b", "digest": "sha256:other-digest"})
    (repo / "configs" / "local.toml").write_text(server.settings_text("other-model:2b"), encoding="utf-8")
    result = label(repo)
    assert result.labeler == "llm:other-model-2b:p1" and result.counts["labeled"] == 1
    assert asked(server) == [f"제목: {ROOF}"] * 2


def test_another_prompt_version_is_another_labeler_and_asks_again(repo, server):
    store(repo, news(ROOF))
    server.chat_replies += replies("햇빛", "바람")
    label(repo)
    with open(repo / "configs" / "local.toml", "a", encoding="utf-8") as local:
        local.write("bucket_prompt_version = 2\n")                 # local.toml 의 끝이 [theme] 표다
    result = label(repo)
    assert result.labeler == "llm:fake-model-1b:p2" and result.counts["labeled"] == 1
    assert asked(server) == [f"제목: {ROOF}"] * 2


# ── 실행 기록 ─────────────────────────────────────────────────────────────────

def test_the_run_record_holds_the_conditions_and_counts(repo, server):
    store(repo, news(ROOF))
    server.chat_replies += replies("햇빛")
    result = label(repo, limit=5)
    conn = connect(settings_of(repo).db_file)
    run = last_run(conn, RUN_KIND)
    conn.close()
    assert run["status"] == "ok"
    config = run["config"]
    assert (config["source"], config["labeler"], config["theme_group"]) == ("news", LABELER, result.theme_group)
    assert (config["model"], config["bucket_prompt_version"], config["limit"]) == ("fake-model:1b", 1, 5)
    assert config["buckets"] == ["햇빛", "바람", "관계없음"]
    assert config["first_question"] == settings_of(repo).llm.first_question
    assert len(config["question_fingerprint"]) == 12
    assert run["counts"]["labeled"] == 1 and run["counts"]["model_digest"] == "sha256:fake-digest"


def test_a_stopped_run_is_recorded_as_failed_with_its_counts(repo, server):
    store(repo, news(ROOF, BLADE))
    server.chat_replies += replies("햇빛")
    label(repo)
    conn = connect(settings_of(repo).db_file)
    run = last_run(conn, RUN_KIND)
    conn.close()
    assert run["status"] == "failed" and run["counts"]["labeled"] == 1


# ── 시작하지 못할 때 ──────────────────────────────────────────────────────────

def test_a_server_that_is_off_stops_before_anything_is_made(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    with pytest.raises(STOPS, match="LLM 서버에 닿지 못했습니다"):
        label(repo)
    assert not (repo / "data").exists()


# ── 명령 ──────────────────────────────────────────────────────────────────────

def command(*arguments: str) -> int:
    return label_theme.main(["--traps", str(TRAPS_NUMBER), *arguments])


def test_the_command_prints_what_it_labeled(repo, server, capsys):
    store(repo, news(ROOF, BLADE, SNACK))
    server.chat_replies += [*replies("햇빛", "햇빛"), chat_reply("모르겠습니다"), *replies("예", "아니오")]
    assert command() == 0
    out = capsys.readouterr().out
    assert f"[테마 라벨] 라벨러 {LABELER}, 묶음 " in out and f"(theme_traps_{TRAPS_NUMBER}.toml), 출처 news\n" in out
    assert "[테마 라벨] 이번에 붙인 것 3건, 그중 답을 읽지 못한 것 1건, 아직 안 붙인 것 0건\n" in out
    assert ("[테마 라벨]   햇빛: 2건\n[테마 라벨]   바람: 0건\n[테마 라벨]   관계없음: 0건\n"
            "[테마 라벨]   답을 읽지 못함: 1건\n") in out


def test_the_command_takes_a_limit(repo, server, capsys):
    store(repo, news(ROOF, BLADE))
    server.chat_replies += replies("햇빛", "예")
    assert command("--limit", "1") == 0
    assert "이번에 붙인 것 1건, 그중 답을 읽지 못한 것 0건, 아직 안 붙인 것 1건" in capsys.readouterr().out


# ── 명령: 다 붙인 뒤 테마 확인을 이어서 돌린다 ────────────────────────────────

def test_the_command_goes_on_to_confirm_the_news_in_theme_buckets(repo, server, capsys):
    store(repo, news(ROOF, BLADE, SNACK))
    server.chat_replies += [*replies("햇빛", "바람", "관계없음"), *replies("예", "아니오")]
    assert command() == 0
    out = capsys.readouterr().out
    assert out.index("[테마 라벨] 이번에 붙인 것 3건") < out.index("[테마 확인] 확인한 쪽 llm:fake-confirmer-1b:p1")
    assert "[테마 확인] 이번에 물은 것 2건 (확인됨 1건, 걸러짐 1건, 답을 읽지 못함 0건), 아직 묻지 않은 것 0건\n" in out
    asked_models = [body["model"] for body in server.chat_bodies]
    assert asked_models == ["fake-model:1b"] * 3 + ["fake-confirmer:1b"] * 2     # 칸을 다 고른 뒤에 확인하는 모델로 바꾼다


def test_the_command_does_not_confirm_when_labeling_stopped_midway(repo, server, capsys):
    store(repo, news(ROOF, BLADE))
    server.chat_replies += replies("햇빛")
    assert command() == 1
    assert "[테마 확인]" not in capsys.readouterr().out


def test_the_command_ends_with_one_when_confirming_stopped_midway(repo, server, capsys):
    store(repo, news(ROOF, BLADE))
    server.chat_replies += replies("햇빛", "바람", "예")                   # 둘째 확인의 답은 준비하지 않았다
    assert command() == 1
    out = capsys.readouterr().out
    assert "[테마 확인] 멈춤: " in out and "[테마 확인] 멈추기 전에 물어서 저장한 것 1건\n" in out


def test_the_command_ends_with_two_when_the_confirming_model_is_not_on_the_server(repo, server, capsys):
    store(repo, news(ROOF))
    server.models[:] = [model for model in server.models if model["name"] == "fake-model:1b"]
    server.chat_replies += replies("햇빛")
    assert command() == 2
    out = capsys.readouterr().out
    assert "[테마 라벨] 이번에 붙인 것 1건" in out                         # 붙인 것은 남는다
    assert "[테마 확인] 시작하지 못함: LLM 서버에 모델이 없습니다: fake-confirmer:1b" in out


def test_the_command_refuses_a_limit_below_one(repo, server):
    with pytest.raises(SystemExit):
        command("--limit", "0")
    assert server.received == []


def test_the_command_says_when_it_stopped_midway(repo, server, capsys):
    store(repo, news(ROOF, BLADE))
    server.chat_replies += replies("햇빛")
    assert command() == 1
    out = capsys.readouterr().out
    assert "[테마 라벨] 멈춤: " in out and "[테마 라벨] 멈추기 전에 붙여서 저장한 것 1건\n" in out


def test_the_command_says_why_it_could_not_start(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    assert command() == 2
    assert "[테마 라벨] 시작하지 못함: LLM 서버에 닿지 못했습니다" in capsys.readouterr().out


def test_the_command_says_when_the_trap_file_is_missing(repo, server, capsys):
    assert label_theme.main(["--traps", "7"]) == 2
    out = capsys.readouterr().out
    assert "[테마 라벨] 실행할 수 없음" in out and "그 번호의 테마 함정 파일이 없습니다" in out
    assert server.received == []
