"""시험용 가짜 네이버 뉴스 검색. 아래 기사는 모두 지어낸 것이고 실제 응답을 옮긴 것이 아니다.

응답의 모양(항목 이름)은 NAVER API HUB 문서 '뉴스 검색 결과 조회'를 따랐다.
"""
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

from kmec.collect.news import ID_HEADER, NEWS_URL, SECRET_HEADER

CLIENT_ID = "fakeclient"
CLIENT_SECRET = "FakeSecret0123456789FakeSecret0123456789"   # 40자리 가짜 값
SEOUL = timezone(timedelta(hours=9))


def article(number: int, published_at: datetime, title: str | None = None) -> dict:
    """네이버가 돌려주는 모양의 기사 한 건."""
    return {
        "title": title if title is not None else f"시험 기사 {number}",
        "originallink": f"https://press.example.invalid/articles/{number}",
        "link": f"https://news.example.invalid/read/{number}",
        "description": f"시험 기사 {number}의 요약",
        "pubDate": format_datetime(published_at),
    }


def articles_from(newest: datetime, count: int, minutes_apart: int = 10, first_number: int = 1) -> list[dict]:
    """newest부터 일정한 간격으로 거슬러 올라가는 기사 count건 (새 기사가 먼저)."""
    return [article(first_number + n, newest - timedelta(minutes=minutes_apart * n)) for n in range(count)]


class FakeNaver:
    """검색어별로 넣어 둔 기사(새 기사가 먼저)를 쪽으로 나눠 돌려준다."""

    def __init__(self, articles: dict[str, list[dict]] | None = None):
        self.articles = articles or {}
        self.calls: list[dict] = []            # 받은 요청 변수
        self.headers: list[dict] = []          # 받은 요청 머리
        self.scripted: list[dict | Exception] = []  # 먼저 내보낼 응답이나 오류

    def __call__(self, url: str, params: dict, timeout: float, headers: dict) -> dict:
        assert url == NEWS_URL
        assert set(headers) == {ID_HEADER, SECRET_HEADER}
        self.calls.append(dict(params))
        self.headers.append(dict(headers))
        if self.scripted:
            outcome = self.scripted.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        found = self.articles.get(params["query"], [])
        start, size = int(params["start"]), int(params["display"])
        page = found[start - 1: start - 1 + size]
        return {
            "lastBuildDate": format_datetime(datetime(2026, 1, 5, 9, 0, tzinfo=SEOUL)),
            "total": len(found), "start": start, "display": len(page), "items": page,
        }
