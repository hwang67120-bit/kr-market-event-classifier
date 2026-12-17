"""뉴스 원본 → 문서. 아래 제목은 모두 지어낸 것이다."""
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone

import pytest

from kmec.collect.normalize import (
    Exclusion,
    clean_news_title,
    news_converter,
    news_document,
    normalize,
)
from kmec.domain.document import Document, news_doc_id
from kmec.domain.stocks import Stock
from kmec.store.db import connect, excluded_by_reason, iter_documents
from kmec.store.raw_files import append_raw

SEOUL = timezone(timedelta(hours=9))
CAR = Stock("000001", "시험자동차", "시험차", lookalikes=("시험차증권",))
MAKER = Stock("000002", "시험전자", "시험전자")
LISTED_STOCKS = {CAR.code: CAR}
T1 = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)


def raw(stock=CAR, title="시험차, 신차 출시", number=1, published_at="2026-01-05T23:57:00+09:00", **changes):
    """수집이 원본 파일에 쓰는 것과 같은 모양의 (키, 내용)."""
    link = f"https://news.example.invalid/read/{number}"
    payload = {"stock_code": stock.code, "corp_name": stock.name, "query": stock.query, "title": title,
               "link": link, "originallink": f"https://press.example.invalid/{number}",
               "published_at": published_at}
    payload.update(changes)
    return f"{stock.code}:{link}", payload


def convert(key, payload):
    return news_document(key, payload, LISTED_STOCKS)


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

def test_an_article_naming_the_company_becomes_a_document():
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
    "시험자동차, 주주총회 소집",              # 검색어가 아닌 정식 이름
    "오늘 시험차가 공장을 열었다",            # 조사가 붙음
    "시험차·시험차증권, 같은 날 주주총회",     # 비슷한 다른 이름과 함께
    "[단독] 시험차 임원 인사",
])
def test_titles_that_name_the_company_are_kept(title):
    assert isinstance(convert(*raw(title=title)), Document)


@pytest.mark.parametrize("title, exclusion", [
    ("코스피 상승 마감", Exclusion("no_company_name")),
    ("시험 차량 판매 증가", Exclusion("no_company_name")),
    ("시험전자, 공급계약 체결", Exclusion("no_company_name")),                  # 다른 회사 기사
    ("시험차증권, 대표이사 선임", Exclusion("other_company_name", "시험차증권")),
    ("<b>시험차</b>증권, 유상증자", Exclusion("other_company_name", "시험차증권")),  # 꼬리표로 쪼개져 있어도
    ("<b></b>", Exclusion("empty_title")),
    ("  \n ", Exclusion("empty_title")),
])
def test_titles_that_do_not_name_the_company_are_excluded_with_a_reason(title, exclusion):
    assert convert(*raw(title=title)) == exclusion


def test_lookalikes_apply_only_to_their_own_stock():
    """목록에 없는 종목은 비슷한 다른 이름 없이 본다."""
    key, payload = raw(stock=MAKER, title="시험전자서비스, 운영 시간 변경")
    assert isinstance(convert(key, payload), Document)
    listed = {MAKER.code: replace(MAKER, lookalikes=("시험전자서비스",))}
    assert news_document(key, payload, listed) == Exclusion("other_company_name", "시험전자서비스")


def test_aliases_in_the_stock_list_count_as_the_company_name():
    key, payload = raw(title="<b>시차</b>, 공장 증설 결정")
    assert convert(key, payload) == Exclusion("no_company_name")              # 적어 두지 않으면 이름이 아니다
    listed = {CAR.code: replace(CAR, aliases=("시차",))}
    assert news_document(key, payload, listed).title == "시차, 공장 증설 결정"
    assert news_document(*raw(title="시험차증권, 유상증자"), listed) \
        == Exclusion("other_company_name", "시험차증권")                        # 비슷한 다른 이름은 그대로 뺀다
    other = raw(stock=MAKER, title="시차, 공장 증설 결정")
    assert news_document(*other, listed) == Exclusion("no_company_name")      # 다른 종목의 줄인 이름은 쓰지 않는다


def test_the_company_name_and_query_come_from_the_record_not_the_list():
    """종목 목록의 이름이 나중에 바뀌어도, 받을 때 적어 둔 이름과 검색어로 본다."""
    renamed = {CAR.code: replace(CAR, name="새이름자동차", query="새이름차")}
    assert isinstance(news_document(*raw(title="시험차, 신차 출시"), renamed), Document)
    assert news_document(*raw(title="새이름차, 신차 출시"), renamed) == Exclusion("no_company_name")


def test_a_blank_query_falls_back_to_the_company_name():
    assert isinstance(convert(*raw(title="시험자동차 공시", query="  ")), Document)
    assert convert(*raw(title="아무 제목", query="  ")) == Exclusion("no_company_name")   # 빈 검색어는 어디에도 없다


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


def test_news_converter_takes_aliases_and_lookalikes_from_the_stock_list():
    with_alias = news_converter([replace(CAR, aliases=("시차",)), MAKER])
    assert isinstance(with_alias(*raw(title="시차, 공장 증설 결정")), Document)
    convert_with_list = news_converter([CAR, MAKER])
    assert convert_with_list(*raw(title="시차, 공장 증설 결정")) == Exclusion("no_company_name")
    assert convert_with_list(*raw(title="시험차증권 유상증자")) == Exclusion("other_company_name", "시험차증권")
    assert isinstance(convert_with_list(*raw(title="시험차 신차")), Document)
    assert isinstance(news_converter([])(*raw(title="시험차증권 유상증자")), Document)   # 목록이 없으면 가리지 못한다


# ── 원본 전체 ─────────────────────────────────────────────────────────────────

@pytest.fixture
def raw_dir(tmp_path):
    return tmp_path / "raw"


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "kmec.db")
    yield connection
    connection.close()


def test_news_raw_records_become_documents_or_exclusions(raw_dir, conn):
    day = date(2026, 1, 5)
    append_raw(raw_dir, "news", day, [
        raw(title="시험차, 신차 출시", number=1),
        raw(title="코스피 상승 마감", number=2),
        raw(title="시험차증권, 대표이사 선임", number=3),
        raw(stock=MAKER, title="시험전자·시험차, 공동 개발", number=4),
        raw(title="시험전자·시험차, 공동 개발", number=4),        # 같은 기사가 두 종목에 걸림
    ], T1)
    result = normalize(conn, raw_dir, "news", news_converter([CAR, MAKER]))
    assert (result.raw_keys, result.documents_new, result.excluded_new) == (5, 3, 2)
    assert excluded_by_reason(conn, "news") == {"no_company_name": 1, "other_company_name": 1}
    documents = list(iter_documents(conn, source="news"))
    assert sorted((d.stock_code, d.title) for d in documents) == [
        ("000001", "시험전자·시험차, 공동 개발"), ("000001", "시험차, 신차 출시"),
        ("000002", "시험전자·시험차, 공동 개발")]
    assert len({d.doc_id for d in documents}) == 3                  # 종목마다 문서가 따로다

    again = normalize(conn, raw_dir, "news", news_converter([CAR, MAKER]))
    assert (again.documents_new, again.documents_existing, again.excluded_existing) == (0, 3, 2)


def test_news_cannot_be_normalized_without_a_converter(raw_dir, conn):
    """뉴스는 종목 목록이 있어야 가릴 수 있다. 정제 함수를 넘기지 않으면 멈춘다."""
    with pytest.raises(ValueError):
        normalize(conn, raw_dir, "news")
