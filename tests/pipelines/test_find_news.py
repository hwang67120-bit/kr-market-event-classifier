import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import date, datetime, time, timezone
from pathlib import Path

import pytest

from kmec.domain import news_search
from kmec.domain.categories import PARSE_FAIL, NotACategory, load_categories
from kmec.domain.document import Document, news_doc_id
from kmec.domain.label import Label
from kmec.domain.news_query import InvalidDayRange, NewsQuery, days_between
from kmec.domain.settings import load_settings
from kmec.domain.stocks import NotAListedStock, Stock, load_stocks
from kmec.domain.tags import InvalidTags, Tag, load_tags
from kmec.label.llm import labeler_name
from kmec.label.tag_llm import tagger_name
from kmec.pipelines import find_news as find_news_pipeline
from kmec.pipelines import news_chat
from kmec.pipelines.find_news import (
    CANNOT_RUN,
    ROWS_SHOWN_BY_DEFAULT,
    SEARCHED,
    conditions_text,
    find_news,
    query_from,
    report_lines,
)
from kmec.store.db import SCHEMA_VERSION, _TABLES_BY_VERSION, add_document, connect
from kmec.store.labels import add_label
from kmec.store.news_tags import StoredTags, add_news_tags

# 아래 회사, 제목, 주소는 모두 시험용으로 지어낸 것이다.
REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 9, tzinfo=timezone.utc)
STOCK_TEXT = ('[[stocks]]\ncode = "000001"\nname = "가나다전자"\nquery = "가나다"\naliases = ["가전"]\n'
              '[[stocks]]\ncode = "000002"\nname = "라마바중공업"\n')
MAKER = Stock("000001", "가나다전자", "가나다", aliases=("가전",))
YARD = Stock("000002", "라마바중공업", "라마바중공업")
HBM, SHIP, CHIPS = Tag("반도체", "HBM"), Tag("조선", "컨테이너선"), Tag("반도체")


def link(number: int) -> str:
    return f"https://news.example.invalid/{number}"


def news(number: int, title: str, day: int, hour: int, stock: Stock = MAKER) -> Document:
    return Document(news_doc_id(stock.code, link(number)), "news", stock.code, stock.name, title,
                    date(2026, 1, day), time(hour, 0), source_url=link(number))


ORDER = news(1, "가나다, HBM 대량 수주", day=8, hour=15)
DIVIDEND = news(3, "가나다, 결산 배당 확정", day=8, hour=11)
MARKET = news(4, "반도체주 강세에 지수 상승", day=8, hour=9)          # 제목에 회사 이름이 없다 (종목 미확인)
PLANT = news(2, "가나다, HBM 새 공장 착공", day=7, hour=10)
ORDER_AGAIN = news(6, "가나다, HBM 대량 수주", day=7, hour=9)        # 같은 제목의 다른 기사
YARD_ORDER = news(5, "라마바중공업, 컨테이너선 2척 수주", day=6, hour=9, stock=YARD)
ALL_NEWS = [ORDER, DIVIDEND, MARKET, PLANT, ORDER_AGAIN, YARD_ORDER]      # 새 것부터
TAGS = {ORDER: {HBM}, PLANT: {HBM}, DIVIDEND: set(), MARKET: {CHIPS}, YARD_ORDER: {SHIP}, ORDER_AGAIN: {HBM}}
EVENTS = {ORDER: "contract", PLANT: "other", DIVIDEND: "shareholder_return", MARKET: "other",
          YARD_ORDER: "contract", ORDER_AGAIN: "contract"}
ORDER_ANSWER = json.dumps({"category": "contract", "evidence": "HBM 대량 수주", "reason": "수주했다는 제목입니다."},
                          ensure_ascii=False)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """실제 설정 파일을 복사해 만든 임시 저장소에 시험용 종목을 넣는다. 태그와 범주는 실제 것을 쓴다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs",
                    ignore=shutil.ignore_patterns("local.toml"))
    (tmp_path / "repo" / "configs" / "stocks.toml").write_text(STOCK_TEXT, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo):
    return load_settings(repo / "configs")


@pytest.fixture
def categories(settings):
    return load_categories(settings.categories_file)


def tagger_of(settings) -> str:
    return tagger_name(settings.llm.model, settings.tags.prompt_version, settings.tags.method,
                       load_tags(settings.tags_file))


def event_labeler_of(settings) -> str:
    return labeler_name(settings.llm.model, settings.llm.prompt_version)


def store(settings, documents=ALL_NEWS, tags=TAGS, events=EVENTS, answers=None) -> None:
    """뉴스를 넣고, 준 것만큼 태그와 사건의 종류를 붙인다. answers는 문서 → 저장된 모델의 답 원문."""
    answers = answers or {}
    conn = connect(settings.db_file)
    for document in documents:
        add_document(conn, document, raw_key=f"{document.stock_code}:{document.source_url}")
        if document in tags:
            add_news_tags(conn, document.doc_id, tagger_of(settings), StoredTags(frozenset(tags[document]), 0), NOW)
        if document in events:
            add_label(conn, Label(document.doc_id, event_labeler_of(settings), events[document], 1,
                                  answers.get(document)), NOW)
    conn.close()


@pytest.fixture
def stored(settings):
    store(settings)
    return settings


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def titles(found) -> list[str]:
    return [row.document.title for row in found.rows]


def on(first: int | None, last: int | None):
    return days_between(first and date(2026, 1, first), last and date(2026, 1, last))


# ── 찾기 ──────────────────────────────────────────────────────────────────────

def test_the_tool_and_the_chat_search_with_the_same_code():
    assert find_news_pipeline.search is news_search.search
    assert news_chat.search is news_search.search


def test_without_conditions_every_title_comes_once_newest_first(stored):
    found = find_news(stored, NewsQuery())
    assert (found.stored, found.found_count, found.without_tags, found.without_event) == (6, 5, 0, 0)
    assert titles(found) == [ORDER.title, DIVIDEND.title, MARKET.title, PLANT.title, YARD_ORDER.title]
    assert found.rows[0].document.doc_id == ORDER.doc_id         # 같은 제목은 가장 새 문서로 남는다
    assert (found.tagger, found.event_labeler) == (tagger_of(stored), event_labeler_of(stored))


def test_a_stock_condition_keeps_only_titles_that_name_the_company(stored):
    found = find_news(stored, NewsQuery(stocks=(MAKER,)))
    assert titles(found) == [ORDER.title, DIVIDEND.title, PLANT.title]     # 회사 이름이 없는 제목은 빠진다
    assert titles(find_news(stored, NewsQuery(stocks=(YARD,)))) == [YARD_ORDER.title]
    assert titles(find_news(stored, NewsQuery(stocks=(MAKER, YARD)))) == [
        ORDER.title, DIVIDEND.title, PLANT.title, YARD_ORDER.title]


def test_day_conditions_include_both_ends_and_may_be_one_sided(stored):
    assert titles(find_news(stored, NewsQuery(days=on(7, 7)))) == [PLANT.title, ORDER.title]
    assert find_news(stored, NewsQuery(days=on(7, 7))).rows[1].document.doc_id == ORDER_AGAIN.doc_id
    assert titles(find_news(stored, NewsQuery(days=on(None, 6)))) == [YARD_ORDER.title]
    assert titles(find_news(stored, NewsQuery(days=on(8, None)))) == [ORDER.title, DIVIDEND.title, MARKET.title]
    assert titles(find_news(stored, NewsQuery(days=on(9, None)))) == []


def test_a_tag_condition_keeps_titles_with_that_tag(stored):
    assert titles(find_news(stored, NewsQuery(tags=frozenset({HBM})))) == [ORDER.title, PLANT.title]
    assert titles(find_news(stored, NewsQuery(tags=frozenset({SHIP, HBM})))) == [
        ORDER.title, PLANT.title, YARD_ORDER.title]
    # 상위 태그만 찾으면 그 아래 세부 태그가 붙은 것도 맞다
    assert titles(find_news(stored, NewsQuery(tags=frozenset({CHIPS})))) == [ORDER.title, MARKET.title, PLANT.title]


def test_an_event_condition_keeps_titles_of_that_kind(stored):
    assert titles(find_news(stored, NewsQuery(events=("contract",)))) == [ORDER.title, YARD_ORDER.title]
    assert titles(find_news(stored, NewsQuery(events=("shareholder_return", "contract")))) == [
        ORDER.title, DIVIDEND.title, YARD_ORDER.title]
    assert titles(find_news(stored, NewsQuery(events=("legal",)))) == []


def test_every_condition_must_hold_at_once(stored):
    query = NewsQuery(stocks=(MAKER,), days=on(8, 8), tags=frozenset({HBM}), events=("contract",))
    found = find_news(stored, query)
    assert titles(found) == [ORDER.title]
    assert found.found_count == 1
    assert titles(find_news(stored, NewsQuery(stocks=(YARD,), tags=frozenset({HBM})))) == []


def test_nothing_matching_gives_zero_rows_and_is_not_called_unchecked(stored):
    found = find_news(stored, NewsQuery(stocks=(MAKER,), events=("legal",)))
    assert (found.found_count, found.rows, found.without_event, found.could_check_nothing) == (0, (), 0, False)
    assert found.checked == 4


def test_max_rows_limits_what_is_shown_but_not_what_is_counted(stored):
    found = find_news(stored, NewsQuery(), max_rows=2)
    assert found.found_count == 5
    assert titles(found) == [ORDER.title, DIVIDEND.title]
    assert ROWS_SHOWN_BY_DEFAULT == 20


def test_filings_are_not_searched(stored):
    conn = connect(stored.db_file)
    add_document(conn, Document("dart:20260108000001", "dart", "000001", "가나다전자", "가나다전자 사업보고서",
                                date(2026, 1, 8)), "20260108000001")
    conn.close()
    found = find_news(stored, NewsQuery())
    assert found.stored == 6
    assert all(row.document.source == "news" for row in found.rows)


# ── 표의 한 줄에 담기는 것 ────────────────────────────────────────────────────

def test_a_row_carries_tags_the_kind_of_event_and_the_source_address(settings, categories):
    store(settings, answers={ORDER: ORDER_ANSWER})
    row = find_news(settings, NewsQuery(stocks=(MAKER,), events=("contract",))).rows[0]
    assert row.document.source_url == link(1)
    assert row.tags == (HBM,)
    assert (row.classification.labeler, row.classification.category, row.classification.category_name) == (
        event_labeler_of(settings), "contract", categories.get("contract").name)
    assert row.classification.evidence.phrases == ("HBM 대량 수주",)
    assert row.classification.evidence.reason == "수주했다는 제목입니다."
    assert (row.is_company_named, row.company) == (True, "가나다전자")


def test_each_row_carries_the_kind_of_event_and_the_tags_of_its_own_document(stored):
    rows = find_news(stored, NewsQuery()).rows
    shown = [ORDER, DIVIDEND, MARKET, PLANT, YARD_ORDER]
    assert [row.classification.category for row in rows] == [EVENTS[document] for document in shown]
    assert [row.tags for row in rows] == [tuple(sorted(TAGS[document])) for document in shown]


def test_tags_of_a_row_come_in_a_fixed_order(settings):
    store(settings, tags={ORDER: {SHIP, HBM, Tag("반도체", "D램")}})
    assert find_news(settings, NewsQuery(stocks=(MAKER,), days=on(8, 8))).rows[0].tags == (
        Tag("반도체", "D램"), HBM, SHIP)


def test_a_title_without_the_company_name_does_not_show_the_company(stored):
    (row,) = [row for row in find_news(stored, NewsQuery()).rows if row.document.doc_id == MARKET.doc_id]
    assert (row.is_company_named, row.company) == (False, "(종목 미확인)")


def test_a_title_naming_the_company_by_an_alias_shows_the_company(settings):
    store(settings, documents=[news(7, "가전, 새 제품 공개", day=8, hour=9)], tags={}, events={})
    (row,) = find_news(settings, NewsQuery(stocks=(MAKER,))).rows
    assert (row.is_company_named, row.company) == (True, "가나다전자")


def test_news_tried_without_any_tag_has_an_empty_tag_list_not_none(stored):
    (row,) = find_news(stored, NewsQuery(events=("shareholder_return",))).rows
    assert row.tags == ()


def test_an_unread_answer_is_shown_as_unread_not_as_a_category(settings):
    store(settings, events={ORDER: PARSE_FAIL})
    row = find_news(settings, NewsQuery(stocks=(MAKER,), days=on(8, 8), tags=frozenset({HBM}))).rows[0]
    assert (row.classification.category, row.classification.category_name) == (PARSE_FAIL, "답을 읽지 못함")
    assert "읽지 못해" in row.classification.evidence.reason


def test_a_phrase_the_model_made_up_is_left_out_of_the_evidence(settings):
    made_up = json.dumps({"category": "contract", "evidence": "사상 최대 실적", "reason": "수주했다는 제목입니다."},
                         ensure_ascii=False)
    store(settings, answers={ORDER: made_up})
    evidence = find_news(settings, NewsQuery(events=("contract",))).rows[0].classification.evidence
    assert evidence.phrases == ()
    assert any("제목에 없어서 뺐습니다" in note for note in evidence.notes)


# ── 붙지 않은 것은 "없었다"고 하지 않는다 ─────────────────────────────────────

def test_news_without_tags_are_shown_without_tags_when_no_tag_is_asked(settings):
    store(settings, tags={}, events={})
    found = find_news(settings, NewsQuery(stocks=(MAKER,)))
    assert titles(found) == [ORDER.title, DIVIDEND.title, PLANT.title]
    assert [(row.tags, row.classification) for row in found.rows] == [(None, None)] * 3
    assert (found.without_tags, found.without_event, found.could_check_nothing) == (0, 0, False)


def test_news_not_tagged_yet_are_counted_apart_when_a_tag_is_asked(settings):
    store(settings, tags={})
    found = find_news(settings, NewsQuery(tags=frozenset({HBM})))
    assert (found.found_count, found.without_tags, found.checked, found.could_check_nothing) == (0, 6, 0, True)


def test_news_without_an_event_label_are_counted_apart_when_an_event_is_asked(settings):
    store(settings, events={})
    found = find_news(settings, NewsQuery(events=("contract",)))
    assert (found.found_count, found.without_event, found.checked, found.could_check_nothing) == (0, 6, 0, True)


def test_partly_tagged_news_give_what_was_found_and_how_many_were_not_checked(settings):
    store(settings, tags={ORDER: {HBM}, DIVIDEND: set()})
    found = find_news(settings, NewsQuery(tags=frozenset({HBM})))
    assert titles(found) == [ORDER.title]
    assert (found.without_tags, found.checked, found.could_check_nothing) == (4, 2, False)


def test_only_news_passing_the_stock_and_day_count_as_not_checked(settings):
    store(settings, tags={})
    found = find_news(settings, NewsQuery(stocks=(YARD,), tags=frozenset({SHIP})))
    assert (found.without_tags, found.could_check_nothing) == (1, True)


def test_tags_and_labels_of_others_are_not_used(settings):
    store(settings, tags={}, events={})
    conn = connect(settings.db_file)
    add_news_tags(conn, ORDER.doc_id, "llm:other-model:p1:tag-c:aaaaaaaaaaaa", StoredTags(frozenset({HBM}), 0), NOW)
    add_label(conn, Label(ORDER.doc_id, "llm:other-model:p1", "contract", 1), NOW)
    conn.close()
    assert find_news(settings, NewsQuery(tags=frozenset({HBM}))).without_tags == 6
    assert find_news(settings, NewsQuery(events=("contract",))).without_event == 6
    row = find_news(settings, NewsQuery(stocks=(MAKER,), days=on(8, 8))).rows[0]
    assert (row.tags, row.classification) == (None, None)


# ── 자료를 바꾸지 않는다 ──────────────────────────────────────────────────────

def test_a_missing_database_is_not_created(settings):
    found = find_news(settings, NewsQuery(stocks=(MAKER,)))
    assert (found.stored, found.found_count, found.rows, found.could_check_nothing) == (0, 0, (), False)
    assert not settings.db_file.exists() and not settings.data_dir.exists()


def test_searching_leaves_the_database_file_as_it_was(stored):
    before = fingerprint(stored.db_file)
    find_news(stored, NewsQuery())
    find_news(stored, NewsQuery(stocks=(MAKER,), tags=frozenset({HBM}), events=("contract",)))
    assert fingerprint(stored.db_file) == before
    assert sorted(path.name for path in stored.data_dir.iterdir()) == ["kmec.db"]


@pytest.mark.parametrize("version", range(1, SCHEMA_VERSION))
def test_an_older_database_is_searched_without_being_raised(settings, version):
    """태그 표가 없는 옛 판의 파일도 그대로 읽는다. 태그는 "아직 붙지 않음"이다."""
    settings.data_dir.mkdir(parents=True)
    old = sqlite3.connect(settings.db_file)
    old.executescript("".join(_TABLES_BY_VERSION[:version]) + f"PRAGMA user_version = {version};")
    old.execute("INSERT INTO document (doc_id, source, raw_key, stock_code, corp_name, title, pub_date, pub_time)"
                " VALUES (?, 'news', ?, '000001', '가나다전자', ?, '2026-01-08', '15:00:00')",
                (ORDER.doc_id, f"000001:{link(1)}", ORDER.title))
    old.commit()
    old.close()
    before = fingerprint(settings.db_file)
    found = find_news(settings, NewsQuery(stocks=(MAKER,)))
    assert titles(found) == [ORDER.title]
    assert (found.rows[0].tags, found.rows[0].document.source_url) == (None, link(1))
    assert find_news(settings, NewsQuery(tags=frozenset({HBM}))).without_tags == 1
    assert fingerprint(settings.db_file) == before


def test_demo_settings_search_the_demo_folder_only(stored):
    assert find_news(stored.for_demo(), NewsQuery()).stored == 0
    assert not stored.for_demo().data_dir.exists()


# ── 보여 주기 ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("query, text", [
    (NewsQuery(), "없음 (모든 뉴스)"),
    (NewsQuery(stocks=(MAKER, YARD)), "종목 가나다전자, 라마바중공업"),
    (NewsQuery(days=on(7, 8)), "날짜 2026-01-07~2026-01-08"),
    (NewsQuery(days=on(7, None)), "날짜 2026-01-07~끝"),
    (NewsQuery(days=on(None, 8)), "날짜 처음~2026-01-08"),
    (NewsQuery(tags=frozenset({SHIP, HBM, CHIPS})), "태그 반도체, 반도체/HBM, 조선/컨테이너선"),
    (NewsQuery(events=("contract", "legal")), "사건의 종류 수주·공급계약, 소송·제재"),
    (NewsQuery(stocks=(MAKER,), days=on(8, 8), tags=frozenset({HBM}), events=("contract",)),
     "종목 가나다전자, 날짜 2026-01-08~2026-01-08, 태그 반도체/HBM, 사건의 종류 수주·공급계약"),
])
def test_conditions_are_written_in_one_line(categories, query, text):
    assert conditions_text(query, categories) == text


def test_the_report_counts_what_was_stored_found_and_shown(stored, categories):
    lines = report_lines(find_news(stored, NewsQuery(stocks=(MAKER,)), max_rows=1), categories, "실제 자료")
    assert lines[:4] == ["자료: 실제 자료 / 조건: 종목 가나다전자",
                         f"태그를 붙인 쪽: {tagger_of(stored)}",
                         f"사건의 종류를 붙인 쪽: {event_labeler_of(stored)}",
                         "저장된 뉴스 6건 가운데 조건에 모두 맞는 것 3건 (같은 제목은 한 번만 셈. 보여 주는 것 1건)"]
    assert lines[4] == f"2026-01-08 가나다전자 | {ORDER.title}"
    assert lines[5] == "  태그: 반도체/HBM"
    assert not any(DIVIDEND.title in line for line in lines)


def test_the_report_says_when_nothing_is_stored(settings, categories):
    lines = report_lines(find_news(settings, NewsQuery()), categories, "견본 자료")
    assert lines[0] == "자료: 견본 자료 / 조건: 없음 (모든 뉴스)"
    assert lines[3:] == ["저장된 뉴스가 없습니다."]


def test_the_report_says_zero_when_nothing_matches(stored, categories):
    lines = report_lines(find_news(stored, NewsQuery(events=("legal",))), categories, "실제 자료")
    assert lines[3:] == ["저장된 뉴스 6건 가운데 조건에 모두 맞는 것 0건 (같은 제목은 한 번만 셈. 보여 주는 것 0건)"]


def test_the_report_says_how_many_news_could_not_be_checked_for_tags(settings, categories):
    store(settings, tags={})
    lines = report_lines(find_news(settings, NewsQuery(tags=frozenset({HBM}))), categories, "실제 자료")
    assert lines[4].startswith("태그가 아직 붙지 않아 살피지 못한 뉴스 6건")
    assert lines[5] == "조건을 살필 수 있는 뉴스가 하나도 없었습니다. 0건은 없다는 뜻이 아닙니다."
    assert len(lines) == 6


def test_the_report_says_how_many_news_could_not_be_checked_for_the_event(settings, categories):
    store(settings, events={ORDER: "contract"})
    lines = report_lines(find_news(settings, NewsQuery(events=("contract",))), categories, "실제 자료")
    assert lines[4].startswith("사건의 종류가 아직 붙지 않아 살피지 못한 뉴스 5건")
    assert lines[5] == f"2026-01-08 가나다전자 | {ORDER.title}"           # 살핀 것이 있으므로 "하나도 없었다"는 말은 없다
    assert not any("하나도 없었습니다" in line for line in lines)


def test_the_report_names_both_when_tags_and_events_are_missing(settings, categories):
    store(settings, tags={ORDER: {HBM}}, events={})
    lines = report_lines(find_news(settings, NewsQuery(tags=frozenset({HBM}), events=("contract",))), categories,
                         "실제 자료")
    assert lines[4].startswith("태그가 아직 붙지 않아 살피지 못한 뉴스 5건")
    assert lines[5].startswith("사건의 종류가 아직 붙지 않아 살피지 못한 뉴스 1건")
    assert lines[6].startswith("조건을 살필 수 있는 뉴스가 하나도 없었습니다.")


# ── 명령 ──────────────────────────────────────────────────────────────────────

def arguments(**given) -> argparse.Namespace:
    return argparse.Namespace(**{"stock": [], "first_day": None, "last_day": None, "tag": [], "event": [], **given})


def conditions(settings, **given) -> NewsQuery:
    return query_from(arguments(**given), load_stocks(settings.stocks_file), load_tags(settings.tags_file),
                      load_categories(settings.categories_file))


def test_conditions_written_by_hand_become_a_news_query(settings):
    query = conditions(settings, stock=["가나다전자", "라마바중공업"], first_day=date(2026, 1, 7),
                       last_day=date(2026, 1, 8), tag=["반도체/HBM", "조선"], event=["수주·공급계약", "legal"])
    assert query == NewsQuery(stocks=(MAKER, YARD), days=on(7, 8), tags=frozenset({HBM, Tag("조선")}),
                              events=("contract", "legal"))
    assert conditions(settings) == NewsQuery()


def test_a_stock_may_be_written_by_its_alias_and_twice(settings):
    assert conditions(settings, stock=["가전", "가나다", "가나다 전자"]).stocks == (MAKER,)
    assert conditions(settings, event=["contract", "수주·공급계약"]).events == ("contract",)


@pytest.mark.parametrize("given, error", [
    ({"stock": ["가나"]}, NotAListedStock),
    ({"stock": ["없는회사"]}, NotAListedStock),
    ({"tag": ["없는태그"]}, InvalidTags),
    ({"tag": ["반도체/없는세부"]}, InvalidTags),
    ({"event": ["없는 범주"]}, NotACategory),
    ({"first_day": date(2026, 1, 9), "last_day": date(2026, 1, 8)}, InvalidDayRange),
])
def test_conditions_that_are_not_in_the_lists_are_refused(settings, given, error):
    with pytest.raises(error):
        conditions(settings, **given)


def test_main_shows_the_found_news(stored, capsys):
    assert find_news_pipeline.main(["--stock", "가나다전자", "--tag", "반도체/HBM", "--event", "수주·공급계약"]) \
        == SEARCHED
    out = capsys.readouterr().out
    assert "[뉴스 찾기] 자료: 실제 자료 / 조건: 종목 가나다전자, 태그 반도체/HBM, 사건의 종류 수주·공급계약" in out
    assert "조건에 모두 맞는 것 1건 (같은 제목은 한 번만 셈. 보여 주는 것 1건)" in out
    assert f"[뉴스 찾기] 2026-01-08 가나다전자 | {ORDER.title}" in out
    assert f"[뉴스 찾기]   원문 주소: {link(1)}" in out
    assert PLANT.title not in out and DIVIDEND.title not in out
    assert all(line.startswith("[뉴스 찾기] ") for line in out.splitlines())


def test_main_takes_days_and_a_limit(stored, capsys):
    assert find_news_pipeline.main(["--from", "2026-01-07", "--to", "2026-01-08", "--limit", "2"]) == SEARCHED
    out = capsys.readouterr().out
    assert "조건: 날짜 2026-01-07~2026-01-08" in out
    assert "조건에 모두 맞는 것 4건 (같은 제목은 한 번만 셈. 보여 주는 것 2건)" in out
    assert DIVIDEND.title in out and MARKET.title not in out
    assert YARD_ORDER.title not in out


def test_main_does_not_write_a_company_on_a_title_without_its_name(stored, capsys):
    assert find_news_pipeline.main(["--tag", "반도체", "--from", "2026-01-08"]) == SEARCHED
    out = capsys.readouterr().out
    assert f"2026-01-08 (종목 미확인) | {MARKET.title}" in out
    assert f"가나다전자 | {MARKET.title}" not in out


def test_main_with_demo_reads_the_demo_folder(stored, capsys):
    assert find_news_pipeline.main(["--demo"]) == SEARCHED
    out = capsys.readouterr().out
    assert "자료: 견본 자료" in out and "저장된 뉴스가 없습니다." in out
    assert not stored.for_demo().data_dir.exists()


def test_main_without_a_database_says_nothing_is_stored_and_makes_no_file(repo, settings, capsys):
    assert find_news_pipeline.main([]) == SEARCHED
    assert "저장된 뉴스가 없습니다." in capsys.readouterr().out
    assert not settings.data_dir.exists()


def test_main_does_not_change_the_database(stored, capsys):
    before = fingerprint(stored.db_file)
    assert find_news_pipeline.main(["--tag", "반도체"]) == SEARCHED
    assert fingerprint(stored.db_file) == before


@pytest.mark.parametrize("argv, said", [
    (["--stock", "가나"], "종목 목록의 종목 하나가 아닙니다"),
    (["--tag", "없는태그"], "태그 묶음에 없는 태그입니다"),
    (["--event", "없는 범주"], "범주 목록에 없습니다"),
    (["--from", "2026-01-09", "--to", "2026-01-08"], "첫날이 끝날보다 늦습니다"),
])
def test_main_stops_on_conditions_it_cannot_use(stored, capsys, argv, said):
    assert find_news_pipeline.main(argv) == CANNOT_RUN
    out = capsys.readouterr().out
    assert "[뉴스 찾기] 실행할 수 없음: " in out and said in out
    assert "저장된 뉴스" not in out


def test_main_stops_on_a_file_that_is_not_this_database(settings, capsys):
    settings.data_dir.mkdir(parents=True)
    other = sqlite3.connect(settings.db_file)
    other.execute("CREATE TABLE something (x)")
    other.close()
    assert find_news_pipeline.main([]) == CANNOT_RUN
    assert "실행할 수 없음" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--limit", "0"], ["--limit", "많이"], ["--from", "어제"], ["--to", "2026-13-01"],
                                  ["가나다전자"], ["--unknown"]])
def test_main_rejects_bad_arguments(repo, argv):
    with pytest.raises(SystemExit):
        find_news_pipeline.main(argv)


def test_the_documented_command_line_really_starts():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "src"
    done = subprocess.run([sys.executable, "-m", "kmec.pipelines.find_news", "--help"],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-500:]
    assert "--stock" in done.stdout and "--tag" in done.stdout and "--event" in done.stdout
