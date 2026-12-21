import io
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url

from kmec.domain.document import Document, dart_doc_id, news_doc_id
from kmec.domain.settings import load_settings
from kmec.pipelines import theme_chat
from kmec.pipelines.label_theme import run_theme_labeling
from kmec.pipelines.theme_chat import (
    FOUND,
    NEWS_SHOWN_PER_REPLY,
    NO_MATCH,
    NO_NEWS,
    NOT_LABELED,
    NOT_UNDERSTOOD,
    chat,
)
from kmec.store.db import add_document, connect

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAPS_NUMBER = 9

# 아래 테마, 말, 회사, 제목은 모두 시험용으로 지어낸 것이다.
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
WANTS_SUN = "해로 전기 만드는 회사 소식 있어?"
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
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{fake.url}"\nmodel = "fake-model:1b"\nretry_wait_seconds = 0\n', encoding="utf-8")
    yield fake
    fake.stop()


def store(repo, documents) -> None:
    conn = connect(load_settings(repo / "configs").db_file)
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)
    conn.close()


def news(*titles: str) -> list[Document]:
    """제목마다 뉴스 한 건. 뒤에 적은 제목일수록 날짜가 늦다."""
    return [Document(news_doc_id("000001", f"https://news.example.invalid/{number}"), "news", "000001",
                     f"회사{number}", title, FIRST_DAY + timedelta(days=number))
            for number, title in enumerate(titles)]


def label_news(repo, server, *buckets: str, limit: int | None = None) -> None:
    """저장된 뉴스에 테마 라벨을 붙인다. 모델이 오래된 뉴스부터 차례로 그 칸들을 고른 것으로 꾸민다.

    붙이면서 서버가 받은 것은 지운다. 그 뒤에 대화가 무엇을 물었는지만 보기 위해서다.
    """
    server.chat_replies += replies(*buckets)
    result = run_theme_labeling(load_settings(repo / "configs"), traps_number=TRAPS_NUMBER, limit=limit)
    assert result.stop_reason is None and result.counts["labeled"] == len(buckets)
    server.received.clear()


def reply_to(repo, message: str = WANTS_SUN):
    result = chat(load_settings(repo / "configs"), message, traps_number=TRAPS_NUMBER)
    assert result.stop_reason is None and result.model == "fake-model:1b"
    return result.reply


def asked(server) -> list[str]:
    """LLM에 물은 것들 (차례대로)."""
    return [body["messages"][1]["content"] for body in server.chat_bodies]


# ── 말 한 번마다 같은 상태에서 시작한다 ───────────────────────────────────────

def test_every_message_starts_the_model_the_same_way(repo, server):
    """앞에 무슨 말을 했든 같은 말에는 같은 답이 나오게, 말마다 모델을 내렸다 올리고 맨 처음 물음을 보낸다."""
    server.chat_replies += replies("관계없음", "관계없음")
    reply_to(repo, "요즘 뜨는 주식 알려 줘")
    reply_to(repo, "요즘 뜨는 주식 알려 줘")
    one_message = ["모델 목록", "모델 내리기", "맨 처음 물음", "물음"]
    assert server.steps == one_message * 2


# ── LLM에는 말 한 번에 한 번만 묻는다 ─────────────────────────────────────────

def test_the_model_is_asked_about_the_message_only_never_about_news_titles(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공"))
    label_news(repo, server, "햇빛", "바람")
    server.chat_replies += replies("햇빛")
    assert reply_to(repo).kind == FOUND
    assert asked(server) == [f"제목: {WANTS_SUN}"]


def test_answering_does_not_change_the_stored_file(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    label_news(repo, server, "햇빛")
    db_file = load_settings(repo / "configs").db_file
    before = db_file.read_bytes()
    server.chat_replies += replies("햇빛")
    reply_to(repo)
    assert db_file.read_bytes() == before


# ── 가드레일 1: 알아듣지 못했으면 그렇다고 답한다 ─────────────────────────────

def test_a_message_about_no_theme_is_not_understood_and_no_news_is_read(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    label_news(repo, server, "햇빛")
    server.chat_replies += replies("관계없음")
    reply = reply_to(repo, "요즘 뜨는 주식 알려 줘")
    assert (reply.kind, reply.theme, reply.looked, reply.found_count, reply.found) == (NOT_UNDERSTOOD, None, 0, 0, ())
    assert reply.text == "무엇을 찾으시는지 알아듣지 못했습니다. 지금 찾을 수 있는 테마는 햇빛, 바람입니다."


def test_an_unreadable_answer_also_counts_as_not_understood(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    server.chat_replies += [chat_reply("무슨 말인지 모르겠습니다")]
    assert reply_to(repo).kind == NOT_UNDERSTOOD
    assert len(server.chat_bodies) == 1


# ── 가드레일 2: 저장된 뉴스가 없으면 없다고 답한다 ────────────────────────────

def test_without_stored_news_it_says_so_and_asks_nothing_more(repo, server):
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.theme, reply.looked, reply.found) == (NO_NEWS, "햇빛", 0, ())
    assert reply.text == '"햇빛" 이야기를 찾으시는군요. 저장된 뉴스가 없어서 알려 드릴 것이 없습니다.'
    assert asked(server) == [f"제목: {WANTS_SUN}"]                 # 알아듣는 물음 한 번뿐
    assert not (repo / "data").exists()                           # DB를 만들지 않는다


def test_filings_do_not_count_as_news(repo, server):
    store(repo, [Document(dart_doc_id("20260102000001"), "dart", "000001", "가나다",
                          "햇빛 발전 설비 공급계약 체결", FIRST_DAY)])
    server.chat_replies += replies("햇빛")
    assert reply_to(repo).kind == NO_NEWS
    assert len(server.chat_bodies) == 1


# ── 가드레일 3: 테마 라벨이 없으면 "없었다"가 아니라 "살피지 못했다"고 답한다 ──

def test_news_without_any_theme_label_were_not_looked_at(repo, server):
    store(repo, news("사아자, 햇빛 발전 단지 착공", "가나다, 지붕 위 판 설치"))
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.theme, reply.looked, reply.found_count, reply.found) == (NOT_LABELED, "햇빛", 0, 0, ())
    assert reply.text == ('"햇빛" 이야기를 찾으시는군요. '
                          "저장된 뉴스 2건을 아직 테마별로 나눠 두지 않아서 살피지 못했습니다.")
    assert asked(server) == [f"제목: {WANTS_SUN}"]


def test_theme_labels_of_changed_buckets_are_not_used(repo, server):
    """칸의 설명을 고치면 예전에 붙인 테마 라벨은 다른 묶음의 것이다. 그것으로 답하지 않는다."""
    store(repo, news("가나다, 지붕 위 판 설치"))
    label_news(repo, server, "햇빛")
    trap_file = repo / "configs" / f"theme_traps_{TRAPS_NUMBER}.toml"
    trap_file.write_text(trap_file.read_text(encoding="utf-8").replace("햇빛으로 전기를 만드는 일", "햇빛으로 물을 데우는 일"),
                         encoding="utf-8")
    server.chat_replies += replies("햇빛")
    assert reply_to(repo).kind == NOT_LABELED


def test_theme_labels_of_another_model_are_not_used(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    label_news(repo, server, "햇빛")
    server.models.append({"name": "other-model:2b", "digest": "sha256:other-digest"})
    (repo / "configs" / "local.toml").write_text(
        f'[llm]\nbase_url = "{server.url}"\nmodel = "other-model:2b"\nretry_wait_seconds = 0\n', encoding="utf-8")
    server.chat_replies += replies("햇빛")
    result = chat(load_settings(repo / "configs"), WANTS_SUN, traps_number=TRAPS_NUMBER)
    assert result.reply.kind == NOT_LABELED


# ── 가드레일 4: 그 테마의 뉴스가 없으면 없다고 답한다 ─────────────────────────

def test_news_of_other_themes_only_means_nothing_found(repo, server):
    store(repo, news("라마바, 날개 공장 준공", "가나다, 신제품 과자 출시"))
    label_news(repo, server, "바람", "관계없음")
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.theme, reply.looked, reply.found_count, reply.found) == (NO_MATCH, "햇빛", 2, 0, ())
    assert reply.text == '"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 2건을 모두 살폈지만 "햇빛" 뉴스는 없었습니다.'


def test_a_title_whose_answer_could_not_be_read_is_not_a_find(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    server.chat_replies += [chat_reply("칸을 모르겠습니다")]
    run_theme_labeling(load_settings(repo / "configs"), traps_number=TRAPS_NUMBER)
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.looked) == (NO_MATCH, 1)


# ── 찾았을 때 ─────────────────────────────────────────────────────────────────

def test_found_news_come_from_the_store_newest_first(repo, server):
    stored = news("가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공", "사아자, 햇빛 발전 단지 착공")
    store(repo, stored)
    label_news(repo, server, "햇빛", "바람", "햇빛")
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.theme, reply.looked, reply.found_count) == (FOUND, "햇빛", 3, 2)
    assert reply.found == (stored[2], stored[0])                  # 저장된 문서 그대로, 최근 것부터
    assert reply.text == '"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 3건을 모두 살펴 2건을 찾았습니다.'


def test_the_theme_that_was_understood_decides_what_is_found(repo, server):
    stored = news("가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공")
    store(repo, stored)
    label_news(repo, server, "햇빛", "바람")
    server.chat_replies += replies("바람")
    reply = reply_to(repo, "바람으로 전기 만드는 곳은?")
    assert (reply.theme, reply.found) == ("바람", (stored[1],))


def test_news_older_than_the_latest_twenty_are_found_too(repo, server):
    """2026-12-21에 드러난 구멍: 최근 20건만 살펴서, 더 오래된 그 테마의 뉴스를 없다고 답했다."""
    stored = news("사아자, 햇빛 발전 단지 착공", *[f"다른 이야기 {number}" for number in range(40)])
    store(repo, stored)
    label_news(repo, server, "햇빛", *["관계없음"] * 40)
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.looked, reply.found) == (FOUND, 41, (stored[0],))
    assert reply.text == '"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 41건을 모두 살펴 1건을 찾았습니다.'


def test_when_more_are_found_than_shown_the_count_is_whole_and_the_newest_are_shown(repo, server):
    assert NEWS_SHOWN_PER_REPLY == 20                             # 이 수를 바꾸면 문서(19번)도 함께 고친다
    stored = news(*[f"햇빛 이야기 {number}" for number in range(23)])
    store(repo, stored)
    label_news(repo, server, *["햇빛"] * 23)
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.looked, reply.found_count) == (FOUND, 23, 23)
    assert reply.found == tuple(reversed(stored[3:]))             # 최근 20건
    assert reply.text.endswith("저장된 뉴스 23건을 모두 살펴 23건을 찾았습니다. 최근 20건만 보여 드립니다.")


# ── 테마 라벨이 일부에만 붙어 있을 때 ─────────────────────────────────────────

def test_news_not_labeled_yet_are_reported_as_not_looked_at(repo, server):
    store(repo, news("라마바, 날개 공장 준공", "가나다, 신제품 과자 출시", "사아자, 햇빛 발전 단지 착공"))
    label_news(repo, server, "바람", "관계없음", limit=2)           # 가장 최근 것(햇빛 뉴스)에는 붙이지 않았다
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.looked) == (NO_MATCH, 2)
    assert reply.text == ('"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 3건 가운데 테마별로 나눠 둔 2건을 살폈지만 '
                          '"햇빛" 뉴스는 없었습니다. 아직 나눠 두지 않은 1건은 살피지 못했습니다.')


def test_a_find_among_partly_labeled_news_also_says_what_was_not_looked_at(repo, server):
    stored = news("가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공", "가나다, 신제품 과자 출시")
    store(repo, stored)
    label_news(repo, server, "햇빛", limit=1)
    server.chat_replies += replies("햇빛")
    reply = reply_to(repo)
    assert (reply.kind, reply.looked, reply.found) == (FOUND, 1, (stored[0],))
    assert reply.text == ('"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 3건 가운데 테마별로 나눠 둔 1건을 살펴 '
                          "1건을 찾았습니다. 아직 나눠 두지 않은 2건은 살피지 못했습니다.")


# ── LLM 쪽 문제 ───────────────────────────────────────────────────────────────

def test_a_server_that_is_off_gives_a_reason_and_no_reply(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    result = chat(load_settings(repo / "configs"), WANTS_SUN, traps_number=TRAPS_NUMBER)
    assert result.reply is None and "LLM 서버에 닿지 못했습니다" in result.stop_reason


def test_a_message_the_server_could_not_answer_gives_a_reason_and_no_reply(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))                      # 말의 답을 준비하지 않았다
    result = chat(load_settings(repo / "configs"), WANTS_SUN, traps_number=TRAPS_NUMBER)
    assert result.reply is None and result.stop_reason


# ── 명령 ──────────────────────────────────────────────────────────────────────

def talk(*arguments: str) -> int:
    return theme_chat.main(["--traps", str(TRAPS_NUMBER), *arguments])


def test_the_command_prints_what_was_said_and_the_reply(repo, server, capsys):
    store(repo, news("가나다, 지붕 위 판 설치"))
    label_news(repo, server, "햇빛")
    server.chat_replies += replies("햇빛", "관계없음")
    assert talk(WANTS_SUN, "오늘 날씨 어때?") == 0
    out = capsys.readouterr().out
    assert "[대화] 모델 fake-model:1b, 찾을 수 있는 테마: 햇빛, 바람\n" in out
    assert f"[대화] 말: {WANTS_SUN}\n[대화] 답: \"햇빛\" 이야기를 찾으시는군요. " in out
    assert "저장된 뉴스 1건을 모두 살펴 1건을 찾았습니다.\n[대화]   2026-01-02 회사0 | 가나다, 지붕 위 판 설치\n" in out
    assert "[대화] 말: 오늘 날씨 어때?\n[대화] 답: 무엇을 찾으시는지 알아듣지 못했습니다." in out


def test_without_messages_they_are_read_line_by_line(repo, server, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{WANTS_SUN}\n\n읽지 않는 줄\n"))
    server.chat_replies += replies("햇빛")
    assert talk() == 0
    out = capsys.readouterr().out
    assert f"말> [대화] 말: {WANTS_SUN}" in out and "저장된 뉴스가 없어서" in out
    assert len(server.chat_bodies) == 1


def test_the_command_says_why_it_could_not_answer(repo, capsys):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    assert talk(WANTS_SUN) == 2
    assert "[대화] 답하지 못함: LLM 서버에 닿지 못했습니다" in capsys.readouterr().out


def test_the_command_says_why_it_cannot_start(repo, server, capsys):
    assert theme_chat.main(["--traps", "7", WANTS_SUN]) == 2
    out = capsys.readouterr().out
    assert "[대화] 실행할 수 없음" in out and "그 번호의 테마 함정 파일이 없습니다" in out
    assert server.received == []
