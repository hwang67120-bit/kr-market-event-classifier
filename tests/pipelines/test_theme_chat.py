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
from kmec.pipelines.theme_chat import FOUND, NEWS_PER_REPLY, NO_MATCH, NO_NEWS, NOT_UNDERSTOOD, chat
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


# ── 가드레일 1: 알아듣지 못했으면 그렇다고 답한다 ─────────────────────────────

def test_a_message_about_no_theme_is_not_understood_and_no_news_is_read(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    server.chat_replies += replies("관계없음")
    reply = reply_to(repo, "요즘 뜨는 주식 알려 줘")
    assert (reply.kind, reply.theme, reply.looked, reply.found) == (NOT_UNDERSTOOD, None, 0, ())
    assert reply.text == "무엇을 찾으시는지 알아듣지 못했습니다. 지금 찾을 수 있는 테마는 햇빛, 바람입니다."
    assert asked(server) == ["제목: 요즘 뜨는 주식 알려 줘"]          # 뉴스 제목은 묻지 않았다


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


# ── 가드레일 3: 그 테마의 뉴스가 없으면 없다고 답한다 ─────────────────────────

def test_news_of_other_themes_only_means_nothing_found(repo, server):
    store(repo, news("라마바, 날개 공장 준공", "가나다, 신제품 과자 출시"))
    server.chat_replies += replies("햇빛", "관계없음", "바람")
    reply = reply_to(repo)
    assert (reply.kind, reply.theme, reply.looked, reply.found) == (NO_MATCH, "햇빛", 2, ())
    assert reply.text == '"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 가운데 최근 2건을 살폈지만 "햇빛" 뉴스는 없었습니다.'
    assert asked(server) == [f"제목: {WANTS_SUN}", "제목: 가나다, 신제품 과자 출시", "제목: 라마바, 날개 공장 준공"]


def test_an_unreadable_answer_about_a_title_is_not_a_find(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치"))
    server.chat_replies += [*replies("햇빛"), chat_reply("칸을 모르겠습니다")]
    assert reply_to(repo).kind == NO_MATCH


# ── 찾았을 때 ─────────────────────────────────────────────────────────────────

def test_found_news_come_from_the_store_newest_first(repo, server):
    stored = news("가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공", "사아자, 햇빛 발전 단지 착공")
    store(repo, stored)
    server.chat_replies += replies("햇빛", "햇빛", "바람", "햇빛")     # 말, 그리고 최근 뉴스부터 차례로
    reply = reply_to(repo)
    assert (reply.kind, reply.theme, reply.looked) == (FOUND, "햇빛", 3)
    assert reply.found == (stored[2], stored[0])                  # 저장된 문서 그대로, 최근 것부터
    assert reply.text == '"햇빛" 이야기를 찾으시는군요. 저장된 뉴스 가운데 최근 3건에서 2건을 찾았습니다.'


def test_the_theme_that_was_understood_decides_what_is_found(repo, server):
    stored = news("가나다, 지붕 위 판 설치", "라마바, 날개 공장 준공")
    store(repo, stored)
    server.chat_replies += replies("바람", "바람", "햇빛")
    reply = reply_to(repo, "바람으로 전기 만드는 곳은?")
    assert (reply.theme, reply.found) == ("바람", (stored[1],))


def test_only_the_latest_twenty_news_are_looked_at(repo, server):
    assert NEWS_PER_REPLY == 20                                   # 이 수를 바꾸면 문서(19번)도 함께 고친다
    stored = news(*[f"제목 {number}" for number in range(22)])
    store(repo, stored)
    server.chat_replies += replies("햇빛", *["바람"] * 20)
    reply = reply_to(repo)
    assert (reply.kind, reply.looked) == (NO_MATCH, 20)
    assert asked(server)[1:] == [f"제목: {document.title}" for document in reversed(stored[2:])]


# ── LLM 쪽 문제 ───────────────────────────────────────────────────────────────

def test_a_server_that_is_off_gives_a_reason_and_no_reply(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\n',
                                                 encoding="utf-8")
    result = chat(load_settings(repo / "configs"), WANTS_SUN, traps_number=TRAPS_NUMBER)
    assert result.reply is None and "LLM 서버에 닿지 못했습니다" in result.stop_reason


def test_a_stop_while_looking_at_news_gives_no_half_answer(repo, server):
    store(repo, news("가나다, 지붕 위 판 설치", "사아자, 햇빛 발전 단지 착공"))
    server.chat_replies += replies("햇빛", "햇빛")                  # 둘째 뉴스의 답은 준비하지 않았다
    result = chat(load_settings(repo / "configs"), WANTS_SUN, traps_number=TRAPS_NUMBER)
    assert result.reply is None and result.stop_reason


# ── 명령 ──────────────────────────────────────────────────────────────────────

def talk(*arguments: str) -> int:
    return theme_chat.main(["--traps", str(TRAPS_NUMBER), *arguments])


def test_the_command_prints_what_was_said_and_the_reply(repo, server, capsys):
    store(repo, news("가나다, 지붕 위 판 설치"))
    server.chat_replies += replies("햇빛", "햇빛", "관계없음")
    assert talk(WANTS_SUN, "오늘 날씨 어때?") == 0
    out = capsys.readouterr().out
    assert "[대화] 모델 fake-model:1b, 찾을 수 있는 테마: 햇빛, 바람\n" in out
    assert f"[대화] 말: {WANTS_SUN}\n[대화] 답: \"햇빛\" 이야기를 찾으시는군요. " in out
    assert "최근 1건에서 1건을 찾았습니다.\n[대화]   2026-01-02 회사0 | 가나다, 지붕 위 판 설치\n" in out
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
