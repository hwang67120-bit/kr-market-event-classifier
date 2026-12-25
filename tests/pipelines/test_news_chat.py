"""새 대화: 조건을 버리지 않고 찾는다. 회사, 제목, 말은 모두 시험용으로 지어낸 것이다."""
import shutil
from datetime import date, datetime, time, timezone
from pathlib import Path

import pytest
from fake_llm_server import FakeLlmServer, chat_reply, unused_local_url
from tag_fixtures import picked_many

from kmec.domain.document import Document, news_doc_id
from kmec.domain.label import Label
from kmec.domain.news_query import DayRange, NewsQuery
from kmec.domain.news_search import Searched, search
from kmec.domain.settings import load_settings
from kmec.domain.stocks import Stock
from kmec.domain.tags import Tag, load_tags
from kmec.label.tag_llm import tagger_name
from kmec.pipelines import news_chat
from kmec.pipelines.news_chat import (
    FOUND,
    NO_MATCH,
    NO_NEWS,
    NOT_CHECKED,
    NOT_UNDERSTOOD,
    chat,
)
from kmec.store.db import add_document, connect
from kmec.store.labels import add_label
from kmec.store.news_tags import StoredTags, add_news_tags

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 9, tzinfo=timezone.utc)
TODAY = date(2026, 1, 9)
STOCK_TEXT = ('[[stocks]]\ncode = "000001"\nname = "가나다전자"\nquery = "가나다"\n'
              '[[stocks]]\ncode = "000002"\nname = "라마바중공업"\n')
MAKER, YARD = Stock("000001", "가나다전자", "가나다"), Stock("000002", "라마바중공업", "라마바중공업")
LISTED = {MAKER.code: MAKER, YARD.code: YARD}
HBM, DRAM, SHIP = Tag("반도체", "HBM"), Tag("반도체", "D램"), Tag("조선", "컨테이너선")
EVENT_LABELER = "llm:fake-model-1b:p1"


def news(number: int, title: str, day: int, stock: Stock = MAKER, at: time | None = None) -> Document:
    return Document(news_doc_id(stock.code, f"https://news.example.invalid/{number}"), "news", stock.code,
                    stock.name, title, date(2026, 1, day), at)


ORDER = news(1, "가나다, HBM 대량 수주", day=8)
PLANT = news(2, "가나다, HBM 새 공장 착공", day=7)
DIVIDEND = news(3, "가나다, 결산 배당 확정", day=8)
MARKET = news(4, "반도체주 강세에 지수 상승", day=8)                 # 제목에 회사 이름이 없다 (종목 미확인)
YARD_ORDER = news(5, "라마바중공업, 컨테이너선 2척 수주", day=6, stock=YARD)
ORDER_AGAIN = news(6, "가나다, HBM 대량 수주", day=7)              # 같은 제목의 다른 기사
ALL_NEWS = [ORDER, PLANT, DIVIDEND, MARKET, YARD_ORDER, ORDER_AGAIN]
TAGS = {ORDER: {HBM}, PLANT: {HBM}, DIVIDEND: set(), MARKET: {Tag("반도체")}, YARD_ORDER: {SHIP}, ORDER_AGAIN: {HBM}}
EVENTS = {ORDER: "contract", PLANT: "other", DIVIDEND: "shareholder_return", MARKET: "other",
          YARD_ORDER: "contract", ORDER_AGAIN: "contract"}


# ── 찾기 (DB 없이) ────────────────────────────────────────────────────────────

def find(query: NewsQuery, documents=ALL_NEWS, tags=TAGS, events=EVENTS) -> Searched:
    newest_first = sorted(documents, key=lambda d: (d.pub_date, d.doc_id), reverse=True)
    return search(query, newest_first, LISTED, {d.doc_id: frozenset(t) for d, t in tags.items()},
                  {d.doc_id: e for d, e in events.items()})


def titles(searched: Searched) -> list[str]:
    return [document.title for document in searched.found]


def test_every_condition_must_hold():
    query = NewsQuery(stocks=(MAKER,), tags=frozenset({HBM}), events=("contract",))
    searched = find(query)
    assert titles(searched) == [ORDER.title]                 # 공장 착공(사건이 다름), 배당(태그가 다름)은 빠진다
    assert (searched.stored, searched.checked) == (6, 4)


def test_the_same_title_is_counted_and_shown_once_with_its_newest_document():
    searched = find(NewsQuery(tags=frozenset({HBM}), events=("contract",)))
    assert searched.found == (ORDER,)


def test_a_stock_condition_keeps_only_titles_that_name_the_company():
    searched = find(NewsQuery(stocks=(MAKER,)))
    assert MARKET.title not in titles(searched)
    assert set(titles(searched)) == {ORDER.title, PLANT.title, DIVIDEND.title}
    assert titles(find(NewsQuery(stocks=(MAKER, YARD)))).count(YARD_ORDER.title) == 1      # 종목끼리는 하나만 맞아도 된다


def test_without_a_stock_condition_titles_without_a_company_name_are_found_too():
    assert titles(find(NewsQuery(tags=frozenset({Tag("반도체")})))) == [ORDER.title, MARKET.title, PLANT.title]


def test_a_day_condition_keeps_only_that_day():
    days = DayRange(date(2026, 1, 8), date(2026, 1, 8), "어제")
    assert titles(find(NewsQuery(stocks=(MAKER,), days=days))) == [ORDER.title, DIVIDEND.title]
    assert find(NewsQuery(stocks=(YARD,), days=days)).found == ()


def test_news_without_tags_or_event_are_counted_as_not_checked_not_as_no_match():
    tags = {document: tags for document, tags in TAGS.items() if document is not PLANT}
    events = {document: event for document, event in EVENTS.items() if document is not ORDER}
    searched = find(NewsQuery(stocks=(MAKER,), tags=frozenset({HBM}), events=("contract",)), tags=tags, events=events)
    assert (searched.without_tags, searched.without_event, searched.checked) == (1, 1, 2)
    assert titles(searched) == [ORDER_AGAIN.title]
    # 조건에 태그나 사건의 종류가 없으면, 그것이 붙지 않은 뉴스도 살핀 것이다
    assert find(NewsQuery(stocks=(MAKER,)), tags={}, events={}).without_tags == 0


# ── 대화 (임시 저장소와 가짜 Ollama) ────────────────────────────────────────

@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에 시험용 종목을 넣는다. 태그와 낱말은 실제 것을 쓴다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    (tmp_path / "repo" / "configs" / "stocks.toml").write_text(STOCK_TEXT, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def server(repo):
    fake = FakeLlmServer().start()
    (repo / "configs" / "local.toml").write_text(fake.settings_text(), encoding="utf-8")
    yield fake
    fake.stop()


def settings_of(repo):
    return load_settings(repo / "configs")


def store(repo, documents=ALL_NEWS, tags=TAGS, events=EVENTS) -> None:
    settings = settings_of(repo)
    tagger = tagger_name(settings.llm.model, settings.tags.prompt_version, settings.tags.method,
                         load_tags(settings.tags_file))
    conn = connect(settings.db_file)
    for document in documents:
        add_document(conn, document, raw_key=document.doc_id)
        if document in tags:
            add_news_tags(conn, document.doc_id, tagger, StoredTags(frozenset(tags[document]), 0), NOW)
        if document in events:
            add_label(conn, Label(document.doc_id, EVENT_LABELER, events[document], 1), NOW)
    conn.close()


def say(repo, message: str):
    result = chat(settings_of(repo), message, today=lambda: TODAY)
    assert result.stop_reason is None
    return result.reply


def test_stock_tag_and_event_are_all_applied(repo, server):
    store(repo)
    reply = say(repo, "가나다 HBM 수주 소식")
    assert reply.kind == FOUND and reply.found_count == 1
    assert [str(found) for found in reply.found] == ["2026-01-08 가나다전자 | 가나다, HBM 대량 수주"]
    assert reply.text.splitlines() == [
        "알아들은 조건: 종목 가나다전자 · 태그 반도체/HBM · 사건 수주·공급계약",
        "조건에 모두 맞는 뉴스는 1건입니다 (같은 제목은 한 번만 셌습니다. 살핀 뉴스 4건)."]
    assert server.received == []                              # 낱말로 다 알아들으면 LLM에 묻지 않는다


@pytest.mark.parametrize("message, shown", [
    ("가나다 배당금 소식", ["가나다, 결산 배당 확정"]),
    ("가나다 어제 뉴스만", ["가나다, HBM 대량 수주", "가나다, 결산 배당 확정"]),
    ("가나다 반도체 수주 뉴스만", ["가나다, HBM 대량 수주"]),
])
def test_a_condition_after_the_stock_is_not_dropped(repo, server, message, shown):
    """종목 뒤의 조건이 말없이 버려져 그 종목의 뉴스 전부가 나오던 말들이다 (docs/design.md 23번)."""
    store(repo)
    assert [found.title for found in say(repo, message).found] == shown


def test_no_match_is_answered_as_zero(repo, server):
    store(repo)
    reply = say(repo, "라마바중공업 HBM 소식")
    assert (reply.kind, reply.found, reply.found_count) == (NO_MATCH, (), 0)
    assert reply.text.splitlines()[-1] == "조건에 모두 맞는 뉴스가 없습니다 (0건). 살핀 뉴스는 1건입니다."
    assert say(repo, "가나다 오늘 뉴스").kind == NO_MATCH                      # 오늘(1월 9일) 뉴스는 없다


def test_words_not_understood_are_named_and_not_used(repo, server):
    store(repo)
    server.chat_replies += [chat_reply(picked_many())]         # 남은 말을 물었지만 맞는 태그가 없다고 답했다
    reply = say(repo, "가나다 뜨는 이야기 알려줘")
    assert reply.kind == FOUND and reply.understood.not_understood == "뜨는 이야기"
    assert reply.text.splitlines()[:2] == [
        "알아들은 조건: 종목 가나다전자",
        '알아듣지 못한 말: "뜨는 이야기" — 이 말은 찾는 데 쓰지 않았습니다.']
    assert server.chat_bodies[0]["messages"][1]["content"].endswith("제목: 뜨는 이야기")     # 종목 이름을 빼고 묻는다


def test_words_the_model_understands_become_a_tag_and_the_reply_says_so(repo, server):
    store(repo)
    server.chat_replies += [chat_reply(picked_many("조선")), chat_reply(picked_many("컨테이너선"))]
    reply = say(repo, "짐 싣는 큰 배 소식")
    assert reply.understood.query.tags == {SHIP} and reply.understood.tags_from_words == "짐 싣는 큰 배"
    assert [found.title for found in reply.found] == [YARD_ORDER.title]
    assert reply.text.splitlines()[:2] == [
        "알아들은 조건: 태그 조선/컨테이너선",
        '("짐 싣는 큰 배"는 낱말로 알아듣지 못해 모델에 물었고, 위의 태그로 알아들었습니다.)']


def test_nothing_is_searched_when_no_condition_is_understood(repo, server):
    store(repo)
    server.chat_replies += [chat_reply(picked_many())]
    reply = say(repo, "요즘 뜨는 주식 알려줘")
    assert (reply.kind, reply.found, reply.checked) == (NOT_UNDERSTOOD, (), 0)
    assert "알아듣지 못했습니다. 뉴스를 살피지 않았습니다." in reply.text


def test_a_title_without_a_company_name_is_shown_without_a_company(repo, server):
    store(repo)
    reply = say(repo, "반도체 뉴스")
    assert "2026-01-08 (종목 미확인) | 반도체주 강세에 지수 상승" in [str(found) for found in reply.found]


def test_news_not_tagged_yet_are_reported_as_not_checked(repo, server):
    store(repo, tags={})
    reply = say(repo, "가나다 HBM 소식")
    assert reply.kind == NOT_CHECKED and reply.found == ()
    assert "조건을 살필 수 있는 뉴스가 없어 찾지 못했습니다. 없다는 뜻이 아닙니다." in reply.text
    assert "태그가 아직 붙지 않아 살피지 못한 뉴스가 4건 있습니다" in reply.text

    store_more = {ORDER: {HBM}}
    conn = connect(settings_of(repo).db_file)
    settings = settings_of(repo)
    tagger = tagger_name(settings.llm.model, settings.tags.prompt_version, settings.tags.method,
                         load_tags(settings.tags_file))
    add_news_tags(conn, ORDER.doc_id, tagger, StoredTags(frozenset(store_more[ORDER]), 0), NOW)
    conn.close()
    partly = say(repo, "가나다 HBM 소식")
    assert partly.kind == FOUND and "살피지 못한 뉴스가 3건" in partly.text


def test_news_without_an_event_label_are_reported_as_not_checked(repo, server):
    store(repo, events={})
    reply = say(repo, "가나다 수주 소식")
    assert reply.kind == NOT_CHECKED and "사건의 종류가 아직 붙지 않아 살피지 못한 뉴스가 4건" in reply.text


def test_no_stored_news_is_answered_without_making_a_database(repo, server):
    reply = say(repo, "가나다 소식")
    assert reply.kind == NO_NEWS and "저장된 뉴스가 없습니다." in reply.text
    assert not (repo / "data").exists()


def test_only_twenty_are_shown_and_the_count_says_how_many_there_are(repo, server):
    many = [news(100 + number, f"가나다, 소식 {number}", day=1 + number % 8) for number in range(25)]
    store(repo, documents=many, tags={}, events={})
    reply = say(repo, "가나다 뉴스")
    assert (len(reply.found), reply.found_count) == (20, 25)
    assert "조건에 모두 맞는 뉴스는 25건입니다" in reply.text and "새 것부터 20건을 보여 드립니다." in reply.text
    assert reply.found[0].pub_date == date(2026, 1, 8)


def test_a_stopped_server_is_reported_only_when_the_model_is_needed(repo):
    (repo / "configs" / "local.toml").write_text(f'[llm]\nbase_url = "{unused_local_url()}"\nretry_wait_seconds = 0\n',
                                                 encoding="utf-8")
    store(repo)
    assert chat(settings_of(repo), "가나다 HBM 수주", today=lambda: TODAY).stop_reason is None    # 묻지 않아도 되는 말
    stopped = chat(settings_of(repo), "가나다 뜨는 이야기", today=lambda: TODAY)
    assert stopped.reply is None and stopped.stop_reason


# ── 명령 ──────────────────────────────────────────────────────────────────────

def test_main_prints_the_conditions_and_the_news(repo, server, capsys):
    store(repo)
    assert news_chat.main(["가나다 HBM 수주 소식", "--today", "2026-01-09"]) == news_chat.ANSWERED
    out = capsys.readouterr().out
    assert "[대화] 말: 가나다 HBM 수주 소식" in out
    assert "[대화] 답: 알아들은 조건: 종목 가나다전자 · 태그 반도체/HBM · 사건 수주·공급계약" in out
    assert "[대화]   2026-01-08 가나다전자 | 가나다, HBM 대량 수주" in out
    assert "찾을 수 있는 종목: 가나다전자, 라마바중공업" in out


def test_main_says_when_it_cannot_run(repo, capsys):
    (repo / "configs" / "chat_words.toml").unlink()
    assert news_chat.main(["가나다 소식"]) == news_chat.NOT_ANSWERED
    assert "실행할 수 없음" in capsys.readouterr().out
