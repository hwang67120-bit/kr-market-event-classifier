"""웹 주소: 브라우저로 열어도 되는 주소만 받는지. 받으면 안 되는 주소의 목록은 test_source_url.py 에 있다."""
from kmec.domain.web_address import WEB_SCHEMES, is_safe_web_address


def test_only_web_addresses_with_a_site_name_are_safe():
    assert WEB_SCHEMES == ("http", "https")
    assert is_safe_web_address("https://news.example.com/article/1?sid=101")
    assert is_safe_web_address("http://news.example.com")
    assert not is_safe_web_address("javascript:alert(1)")
    assert not is_safe_web_address("https://")


def test_something_that_is_not_text_is_not_an_address():
    assert not is_safe_web_address(None)
    assert not is_safe_web_address(b"https://news.example.com")
