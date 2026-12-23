"""원문 주소: 공시나 뉴스 한 건을, 받아 온 곳에서 다시 열어 볼 수 있는 주소 (docs/design.md 26번).

화면의 표에서 제목을 누르면 이 주소가 열린다. 분류가 맞는지 원문을 보고 확인하라는 것이다.

- 주소는 원본 키로 만든다. 공시의 원본 키는 접수번호이고, 뉴스의 원본 키는 "종목코드:기사 주소"다.
- 뉴스의 기사 주소는 밖에서 받은 글자다. 그대로 화면의 링크에 넣으면 안 되는 것이 섞일 수 있다
  (예: 누르면 스크립트가 도는 "javascript:" 주소). 그래서 안전한 주소만 내놓고, 아니면 None 을 준다.
- None 은 "원문 주소를 만들 수 없다"는 뜻이다. 화면은 그때 링크 없이 제목만 보인다.
- 여기서 하는 일은 주소를 고르는 데까지다. 화면에 넣을 때 글자를 바꿔 넣는 일(이스케이프)은 화면이 한다.
"""
import re
from urllib.parse import urlsplit

from kmec.domain.document import RCEPT_NO, SOURCES
from kmec.domain.stocks import STOCK_CODE_PATTERN

# 금융감독원 OPENDART 개발가이드(공시검색)가 "공시뷰어 연결"에 쓰라고 적은 주소다 (2026-12-23에 읽음).
DART_VIEWER = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo="

WEB_SCHEMES = ("http", "https")

# 주소 안에 있으면 안 되는 글자: 빈칸, 줄 바꿈 같은 제어 글자, 따옴표, 꺾쇠, 역빗금.
_UNSAFE_IN_ADDRESS = re.compile(r"""[\s\x00-\x1f\x7f"'<>\\`]""")


def source_url(source: str, raw_key: str) -> str | None:
    """원본 키로 원문 주소를 만든다. 안전한 주소를 만들 수 없으면 None."""
    if source not in SOURCES:
        raise ValueError(f"출처는 {SOURCES} 중 하나여야 합니다: {source!r}")
    if not isinstance(raw_key, str):
        return None
    return _dart_url(raw_key) if source == "dart" else _news_url(raw_key)


def _dart_url(rcept_no: str) -> str | None:
    return DART_VIEWER + rcept_no if RCEPT_NO.fullmatch(rcept_no) else None


def _news_url(raw_key: str) -> str | None:
    stock_code, colon, link = raw_key.partition(":")
    if not colon or not STOCK_CODE_PATTERN.fullmatch(stock_code):
        return None
    return link if is_safe_web_address(link) else None


def is_safe_web_address(address: str) -> bool:
    """브라우저로 열어도 되는 웹 주소인가.

    http 나 https 로 시작하고, 사이트 이름이 있고, 주소에 있으면 안 되는 글자가 없어야 한다.
    "https://아는곳@다른곳/" 처럼 사이트 이름 앞에 다른 이름을 붙여 속이는 주소도 받지 않는다.
    """
    if not isinstance(address, str) or _UNSAFE_IN_ADDRESS.search(address):
        return False
    try:
        parts = urlsplit(address)
        site = parts.hostname
    except ValueError:
        return False
    return parts.scheme in WEB_SCHEMES and bool(site) and "@" not in parts.netloc
