"""뉴스 원본 → 문서. 아래 제목은 모두 지어낸 것이다."""
from datetime import date, datetime, time, timedelta, timezone

import pytest

from kmec.collect.checks import verify_counts
from kmec.collect.normalize import (
    RETIRED_REASONS,
    Exclusion,
    clean_news_title,
    news_document,
    normalize,
)
from kmec.domain.document import Document, news_doc_id
from kmec.domain.stocks import Stock
from kmec.store.db import add_excluded, connect, excluded_by_reason, iter_documents
from kmec.store.raw_files import append_raw

SEOUL = timezone(timedelta(hours=9))
CAR = Stock("000001", "시험자동차", "시험차", lookalikes=("시험차증권",))
MAKER = Stock("000002", "시험전자", "시험전자")
T1 = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)


def raw(stock=CAR, title="시험차, 신차 출시", number=1, published_at="2026-01-05T23:57:00+09:00", **changes):
    """수집이 원본 파일에 쓰는 것과 같은 모양의 (키, 내용)."""
    link = f"https://news.example.invalid/read/{number}"
    payload = {"stock_code": stock.code, "corp_name": stock.name, "query": stock.query, "title": title,
               "link": link, "originallink": f"https://press.example.invalid/{number}",
               "published_at": published_at}
    payload.update(changes)
    return f"{stock.code}:{link}", payload


convert = news_document


# ── 제목 다듬기 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("given, cleaned", [
    ("<b>시험차</b>, 신차 출시", "시험차, 신차 출시"),
    ("<b>시험</b><b>차</b> 출시", "시험차 출시"),
    ("&quot;시험차&quot; 출시 &amp; 판매", '"시험차" 출시 & 판매'),
    ("  시험차,\n 신차   출시 ", "시험차, 신차 출시"),
    ("시험차&nbsp;출시", "시험차 출시"),                     # 끊기지 않는 빈칸도 빈칸 하나로
    ("<단독> 시험차 출시", "<단독> 시험차 출시"),             # 꾸밈 꼬리표가 아닌 <…>는 제목의 글자다
    ("시험차 <B>출시</B>", "시험차 <B>출시</B>"),             # 네이버는 소문자 <b>만 붙인다
    ("<b></b>", ""),
    ("   ", ""),
])
def test_decorations_are_removed_and_nothing_else(given, cleaned):
    assert clean_news_title(given) == cleaned


# ── 한 건 바꾸기 ──────────────────────────────────────────────────────────────

def test_an_article_becomes_a_document_of_the_searched_stock():
    key, payload = raw(title="<b>시험차</b>, &quot;신차&quot; 출시")
    assert convert(key, payload) == Document(
        doc_id=news_doc_id("000001", "https://news.example.invalid/read/1"), source="news",
        stock_code="000001", corp_name="시험자동차", title='시험차, "신차" 출시',
        pub_date=date(2026, 1, 5), pub_time=time(23, 57))


def test_date_and_time_are_korean_whatever_the_stored_timezone():
    key, payload = raw(published_at="2026-01-05T15:30:00+00:00")       # 한국 시간으로는 6일 0시 30분
    document = convert(key, payload)
    assert (document.pub_date, document.pub_time) == (date(2026, 1, 6), time(0, 30))


@pytest.mark.parametrize("title", [
    "코스피 상승 마감",                # 회사 이름이 없는 시장 기사
    "시험전자, 공급계약 체결",          # 다른 회사 기사
    "시험차증권, 대표이사 선임",        # 비슷한 다른 이름만 있는 기사
])
def test_titles_that_do_not_name_the_company_also_become_documents(title):
    """제목이 그 회사를 다루는지는 정제에서 가리지 않는다. 읽을 때 종목 연관성으로 가른다."""
    document = convert(*raw(title=title))
    assert (document.stock_code, document.title) == ("000001", title)


@pytest.mark.parametrize("title", ["<b></b>", "  \n "])
def test_an_empty_title_is_excluded(title):
    assert convert(*raw(title=title)) == Exclusion("empty_title")


def test_the_query_is_not_used_but_must_be_there():
    assert isinstance(convert(*raw(title="아무 제목", query="  ")), Document)


@pytest.mark.parametrize("name", ["stock_code", "corp_name", "query", "title", "link", "published_at"])
@pytest.mark.parametrize("bad", [None, 3, ["x"]])
def test_a_missing_or_wrong_field_is_excluded(name, bad):
    key, payload = raw()
    payload[name] = bad
    assert convert(key, payload) == Exclusion("missing_field", name)
    del payload[name]
    assert convert(key, payload) == Exclusion("missing_field", name)


@pytest.mark.parametrize("changes, reason", [
    ({"stock_code": "000002"}, "key_mismatch"),                   # 키의 종목과 내용의 종목이 다름
    ({"link": "https://news.example.invalid/read/2"}, "key_mismatch"),
    ({"corp_name": "   "}, "empty_corp_name"),
    ({"published_at": "어제"}, "invalid_time"),
    ({"published_at": "2026-01-05T23:57:00"}, "invalid_time"),    # 시간대가 없음
    ({"published_at": ""}, "invalid_time"),
])
def test_broken_records_are_excluded(changes, reason):
    key, payload = raw(**changes)
    key = raw()[0]                      # 키는 고치기 전 것 그대로
    assert convert(key, payload).reason == reason


def test_a_record_that_cannot_be_a_document_is_excluded():
    payload = raw()[1] | {"stock_code": "1", "link": "x"}
    assert convert("1:x", payload).reason == "invalid_document"          # 종목 코드가 6자리가 아님
    payload = raw()[1] | {"link": ""}
    assert convert("000001:", payload).reason == "invalid_document"       # 주소가 비어 있음


def test_the_summary_field_is_not_needed_and_extra_fields_are_ignored():
    key, payload = raw(description="저장하지 않는 요약")
    assert isinstance(convert(key, payload), Document)


# ── 원본 전체 ─────────────────────────────────────────────────────────────────

@pytest.fixture
def raw_dir(tmp_path):
    return tmp_path / "raw"


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


RECORDS = [
    raw(title="시험차, 신차 출시", number=1),
    raw(title="코스피 상승 마감", number=2),
    raw(title="시험차증권, 대표이사 선임", number=3),
    raw(stock=MAKER, title="시험전자·시험차, 공동 개발", number=4),
    raw(title="시험전자·시험차, 공동 개발", number=4),        # 같은 기사가 두 종목에 걸림
    raw(title="<b></b>", number=5),
]


def test_every_news_record_with_a_title_becomes_a_document(raw_dir, conn):
    append_raw(raw_dir, "news", date(2026, 1, 5), RECORDS, T1)
    result = normalize(conn, raw_dir, "news")
    assert (result.raw_keys, result.documents_new, result.excluded_new) == (6, 5, 1)
    assert result.excluded_released == 0
    assert excluded_by_reason(conn, "news") == {"empty_title": 1}
    documents = list(iter_documents(conn, source="news"))
    assert sorted((d.stock_code, d.title) for d in documents) == [
        ("000001", "시험전자·시험차, 공동 개발"), ("000001", "시험차, 신차 출시"),
        ("000001", "시험차증권, 대표이사 선임"), ("000001", "코스피 상승 마감"),
        ("000002", "시험전자·시험차, 공동 개발")]
    assert len({d.doc_id for d in documents}) == 5                  # 종목마다 문서가 따로다

    again = normalize(conn, raw_dir, "news")
    assert (again.documents_new, again.documents_existing, again.excluded_existing) == (0, 5, 1)


def test_records_excluded_by_a_retired_rule_become_documents(raw_dir, conn):
    """그전 규칙(제목에 회사 이름이 없으면 뺌)으로 빼 둔 원본은, 다시 정제하면 문서가 된다."""
    append_raw(raw_dir, "news", date(2026, 1, 5), RECORDS, T1)
    assert RETIRED_REASONS == {"no_company_name", "other_company_name"}
    add_excluded(conn, "news", RECORDS[1][0], "no_company_name")
    add_excluded(conn, "news", RECORDS[2][0], "other_company_name", "시험차증권")

    result = normalize(conn, raw_dir, "news")
    assert (result.documents_new, result.excluded_released, result.excluded_new) == (5, 2, 1)
    assert excluded_by_reason(conn, "news") == {"empty_title": 1}
    assert verify_counts(conn, raw_dir, "news")["documents"] == 5       # 원본 6 = 문서 5 + 뺀 것 1

    again = normalize(conn, raw_dir, "news")
    assert (again.documents_new, again.excluded_released, again.documents_existing) == (0, 0, 5)


def test_a_record_excluded_for_another_reason_stays_excluded(raw_dir, conn):
    """없앤 규칙이 아닌 사유로 뺀 원본을 문서로 만들려 하면, 덮어쓰지 않고 멈춘다."""
    from kmec.store.db import Conflict
    append_raw(raw_dir, "news", date(2026, 1, 5), RECORDS[:1], T1)
    add_excluded(conn, "news", RECORDS[0][0], "empty_title")
    with pytest.raises(Conflict):
        normalize(conn, raw_dir, "news")
    assert excluded_by_reason(conn, "news") == {"empty_title": 1}
    assert list(iter_documents(conn, source="news")) == []
