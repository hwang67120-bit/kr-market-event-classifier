"""웹 주소: 브라우저로 열어도 되는 주소인지 본다.

밖에서 받은 주소를 화면의 링크에 넣기 전에 여기서 거른다.
누르면 스크립트가 도는 주소("javascript:")나 속이는 주소가 링크가 되지 않게 하려는 것이다.
"""
import re
from urllib.parse import urlsplit

WEB_SCHEMES = ("http", "https")

# 주소 안에 있으면 안 되는 글자: 빈칸, 줄 바꿈 같은 제어 글자, 따옴표, 꺾쇠, 역빗금.
_UNSAFE_IN_ADDRESS = re.compile(r"""[\s\x00-\x1f\x7f"'<>\\`]""")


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
