"""원문 주소: 원본 키로 주소를 만들고, 화면의 링크에 넣으면 안 되는 주소는 내놓지 않는지."""
import pytest

from kmec.domain.source_url import DART_VIEWER, is_safe_web_address, source_url

ARTICLE = "https://news.example.com/article/001/0000123?sid=101&mode=LSD"


def test_a_filing_opens_in_the_dart_viewer_by_its_receipt_number():
    assert source_url("dart", "20261216000001") == "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261216000001"
    assert DART_VIEWER.startswith("https://dart.fss.or.kr/")


@pytest.mark.parametrize("raw_key", [
    "2026121600001",                  # 13자리
    "202612160000012",                # 15자리
    "2026121600000a",                 # 글자가 섞임
    "20261216000001&x=1",             # 주소에 다른 값을 덧붙이려는 것
    " 20261216000001",                # 앞에 빈칸
    "20261216000001\n",               # 뒤에 줄 바꿈
    "２０２６１２１６０００００１",      # 전각 숫자 14자
    "dart:20261216000001",            # 원본 키가 아니라 문서 번호
    "",
])
def test_a_filing_key_that_is_not_fourteen_digits_gets_no_address(raw_key):
    assert source_url("dart", raw_key) is None


def test_a_news_article_opens_at_the_address_it_was_received_with():
    assert source_url("news", f"005930:{ARTICLE}") == ARTICLE


def test_the_article_address_is_not_changed_at_all():
    for link in ("http://news.example.com/a?b=1:2", "https://news.example.com:8443/a#top",
                 "https://뉴스.example.com/기사/1", "HTTPS://News.Example.com/A"):
        assert source_url("news", f"005930:{link}") == link


@pytest.mark.parametrize("link", [
    "javascript:alert(1)",                      # 누르면 스크립트가 돈다
    "JavaScript:alert(1)",
    "java\tscript:alert(1)",                    # 브라우저는 탭을 빼고 읽는다
    "data:text/html,<script>alert(1)</script>",
    "javascript://news.example.com/%0aalert(1)",   # 사이트 이름까지 갖춘 스크립트 주소
    "vbscript:msgbox(1)",
    "file:///C:/Windows/system.ini",
    "ftp://news.example.com/a",
    "//news.example.com/a",                     # 방식이 없다
    "news.example.com/a",
    "https://",                                 # 사이트 이름이 없다
    "https:///a",
    "https:news.example.com/a",
    "https:\\\\news.example.com\\a",            # 역빗금
    "https://news.example.com/a\\b",            # 역빗금. 브라우저는 빗금으로 바꿔 읽는다
    "https://other.example.org\\.news.example.com/a",
    "https://news.example.com/a b",             # 빈칸
    "https://news.example.com/a\nb",            # 줄 바꿈
    " https://news.example.com/a",
    'https://news.example.com/a"onmouseover="x',
    "https://news.example.com/a'onmouseover='x",
    "https://news.example.com/<script>",
    "https://news.example.com/a`b",
    "https://news.example.com@other.example.org/a",   # 앞의 이름으로 속이는 주소
    "https://[news.example.com/a",              # 읽을 수 없는 주소
    "",
])
def test_an_address_that_is_not_a_plain_web_address_gets_no_address(link):
    assert source_url("news", f"005930:{link}") is None
    assert not is_safe_web_address(link)


@pytest.mark.parametrize("raw_key", [
    ARTICLE,                          # 종목 코드가 없다 ("https"가 종목 코드 자리에 온다)
    f"5930:{ARTICLE}",                # 종목 코드가 4자리
    f"0059301:{ARTICLE}",             # 종목 코드가 7자리
    f"00593０:{ARTICLE}",             # 전각 숫자
    f":{ARTICLE}",
    "005930",                         # 주소가 없다
    "005930:",
    "",
])
def test_a_news_key_without_a_stock_code_and_an_address_gets_no_address(raw_key):
    assert source_url("news", raw_key) is None


@pytest.mark.parametrize("raw_key", [None, 20261216000001, b"20261216000001", ("005930", ARTICLE)])
def test_a_key_that_is_not_text_gets_no_address(raw_key):
    assert source_url("dart", raw_key) is None
    assert source_url("news", raw_key) is None


def test_the_two_sources_are_not_mixed_up():
    # 공시의 키를 뉴스로, 뉴스의 키를 공시로 넣으면 주소가 나오지 않는다.
    assert source_url("news", "20261216000001") is None
    assert source_url("dart", f"005930:{ARTICLE}") is None


@pytest.mark.parametrize("source", ["", "DART", "blog", None])
def test_an_unknown_source_is_an_error_not_a_missing_address(source):
    with pytest.raises(ValueError, match="출처"):
        source_url(source, "20261216000001")


def test_only_web_addresses_with_a_site_name_are_safe():
    assert is_safe_web_address(ARTICLE)
    assert is_safe_web_address("http://news.example.com")
    assert not is_safe_web_address(None)
    assert not is_safe_web_address(b"https://news.example.com")
