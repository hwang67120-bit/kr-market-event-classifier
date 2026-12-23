from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, time

import pytest

from kmec.domain.document import Document, InvalidDocument, dart_doc_id, news_doc_id

# 아래 값은 모두 시험용으로 지어낸 것이다.
GOOD = Document(
    doc_id="dart:20260102000123",
    source="dart",
    stock_code="000000",
    corp_name="가나다전자",
    title="단일판매ㆍ공급계약체결",
    pub_date=date(2026, 1, 2),
)


def test_valid_document_keeps_its_values():
    assert GOOD.source == "dart"
    assert GOOD.pub_time is None  # DART는 시각을 주지 않는다


def test_news_document_can_carry_a_time():
    doc = replace(GOOD, doc_id=news_doc_id("005930", "https://example.com/a"), source="news",
                  pub_time=time(9, 30))
    assert doc.pub_time == time(9, 30)


def test_document_cannot_be_changed_after_creation():
    with pytest.raises(FrozenInstanceError):
        GOOD.title = "바꾼 제목"


@pytest.mark.parametrize("change", [
    {"source": "blog"},                      # 모르는 출처
    {"doc_id": "news:abc"},                  # 출처와 번호의 앞머리가 다름
    {"doc_id": "dart:"},                     # 앞머리만 있고 값이 없음
    {"stock_code": "12345"},                 # 5자리
    {"stock_code": "1234567"},               # 7자리
    {"stock_code": "00593a"},                # 소문자
    {"corp_name": "  "},                     # 빈 회사 이름
    {"title": ""},                           # 빈 제목
    {"title": None},
    {"pub_date": "2026-01-02"},              # 글자로 된 날짜
    {"pub_date": datetime(2026, 1, 2, 9)},   # 시각이 붙은 날짜
    {"pub_time": "09:30"},                   # 글자로 된 시각
])
def test_invalid_values_are_rejected(change):
    with pytest.raises(InvalidDocument):
        replace(GOOD, **change)


def test_stock_code_may_contain_uppercase_letters():
    assert replace(GOOD, stock_code="0000A0").stock_code == "0000A0"


def test_dart_doc_id_uses_the_receipt_number():
    assert dart_doc_id("20260102000123") == "dart:20260102000123"


@pytest.mark.parametrize("bad", ["", "2026010200012", "202601020001234", "2026010200012a", None])
def test_dart_doc_id_rejects_malformed_receipt_numbers(bad):
    with pytest.raises(InvalidDocument):
        dart_doc_id(bad)


def test_news_doc_id_is_stable_and_distinct():
    first = news_doc_id("000001", "https://example.com/a")
    assert first == news_doc_id("000001", "https://example.com/a")
    assert first == news_doc_id("000001", "  https://example.com/a\n")  # 앞뒤 공백은 무시
    assert first != news_doc_id("000001", "https://example.com/b")
    assert first.startswith("news:000001:") and len(first) == len("news:000001:") + 16


def test_the_same_article_gets_one_document_per_stock():
    """같은 기사가 두 종목의 검색에 걸리면 종목마다 문서가 하나씩 생긴다."""
    assert news_doc_id("000001", "https://example.com/a") != news_doc_id("000002", "https://example.com/a")


@pytest.mark.parametrize("bad", ["", "00001", "00000a", None])
def test_news_doc_id_rejects_malformed_stock_codes(bad):
    with pytest.raises(InvalidDocument):
        news_doc_id(bad, "https://example.com/a")


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_news_doc_id_rejects_empty_links(bad):
    with pytest.raises(InvalidDocument):
        news_doc_id("000001", bad)


# ── 원문 주소 ─────────────────────────────────────────────────────────────────

def test_a_document_has_no_source_address_until_one_is_given():
    assert GOOD.source_url is None


def test_a_document_can_carry_a_safe_source_address():
    address = "https://news.example.com/article/1?sid=101"
    assert replace(GOOD, source_url=address).source_url == address


@pytest.mark.parametrize("address", [
    "javascript:alert(1)",                       # 누르면 스크립트가 돈다
    "javascript://news.example.com/%0aalert(1)",
    "data:text/html,x",
    "ftp://news.example.com/a",
    "https://",
    'https://news.example.com/a"onmouseover="x',
    "https://news.example.com/a b",
    "",
    20260102000001,
])
def test_an_unsafe_source_address_is_rejected(address):
    with pytest.raises(InvalidDocument, match="원문 주소"):
        replace(GOOD, source_url=address)


def test_the_source_address_is_left_out_when_two_documents_are_compared():
    # 원문 주소는 원본 키에서 나오는 값이다. 넣은 문서와 읽어 온 문서가 같다고 볼 수 있어야 한다.
    with_address = replace(GOOD, source_url="https://news.example.com/article/1")
    assert with_address == GOOD
    assert hash(with_address) == hash(GOOD)
    assert replace(with_address, title="다른 제목") != GOOD
