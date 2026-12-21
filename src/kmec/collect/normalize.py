"""원본을 문서로 바꾼다 (docs/design.md 4번).

지키는 것:
- 원본 한 건(키 하나)은 문서가 되거나, 사유와 함께 뺀 목록에 들어간다. 말없이 사라지지 않는다.
- 문서는 빠지지 않는다. 뺀 원본은 그 사유의 규칙을 없앴을 때만 문서가 된다 (RETIRED_REASONS).
- 같은 키의 원본이 여러 번 저장돼 있으면(받은 뒤 내용이 바뀐 경우) **처음 받은 것**으로 문서를 만든다.
  뒤에 온 것은 문서를 바꾸지 않고 건수만 센다. 문서가 바뀌면 이미 붙인 라벨과 어긋나기 때문이다.
- 종목을 골라 내는 일은 여기서 하지 않는다. "지금은 10종목만 본다", "제목이 그 회사를 부르는 것만 본다"
  같은 선택은 문서를 읽을 때 한다 (kmec.domain.relation).
- 몇 번을 다시 돌려도 결과가 같다.

정정 공시는 새 접수번호로 오므로 그 자체가 문서 한 건이 된다 (제목 앞에 [기재정정] 등이 붙어 있다).

뉴스는 제목에 그 회사의 이름이 없어도 문서가 된다 (2026-12-22부터). 검색은 기사 본문까지 찾기 때문에
받은 제목의 대부분은 회사 이름이 없는 기사인데, 그런 기사도 태그로는 찾을 수 있어야 하기 때문이다.
그전에는 이름이 없는 제목을 뺐다. 그때 뺀 원본은 이 파일을 다시 돌리면 문서가 된다.
"""
import html
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from kmec.domain.document import Document, InvalidDocument, dart_doc_id, news_doc_id
from kmec.store.clock import KST
from kmec.store.db import add_document, add_excluded, release_excluded, transaction
from kmec.store.raw_files import iter_raw, raw_days

# 없앤 규칙의 사유. 이 사유로 뺀 원본은 이제 문서가 된다. 다시 정제하면 뺀 목록에서 문서로 옮긴다.
# 2026-12-22: 제목에 회사 이름이 없는 뉴스(no_company_name)와 비슷한 다른 회사 이름만 있는 뉴스
# (other_company_name)를 빼지 않기로 했다 (docs/design.md 23번).
RETIRED_REASONS = frozenset({"no_company_name", "other_company_name"})


@dataclass(frozen=True, slots=True)
class Exclusion:
    reason: str       # 짧은 영문 이름. 사유별로 건수를 센다.
    detail: str = ""


@dataclass(slots=True)
class NormalizeResult:
    raw_records: int = 0          # 원본 파일의 줄 수
    raw_keys: int = 0             # 서로 다른 키의 수
    later_versions: int = 0       # 이미 본 키가 다른 내용으로 다시 온 줄 수 (문서에 반영하지 않음)
    documents_new: int = 0
    documents_existing: int = 0   # 앞선 실행에서 이미 들어간 것
    excluded_new: int = 0
    excluded_existing: int = 0
    excluded_released: int = 0    # 없앤 규칙으로 빠져 있다가 이번에 문서가 된 것 (documents_new에도 들어 있다)
    excluded_by_reason: Counter = field(default_factory=Counter)

    def as_counts(self) -> dict:
        return {
            "raw_records": self.raw_records, "raw_keys": self.raw_keys,
            "later_versions": self.later_versions,
            "documents_new": self.documents_new, "documents_existing": self.documents_existing,
            "excluded_new": self.excluded_new, "excluded_existing": self.excluded_existing,
            "excluded_released": self.excluded_released,
            "excluded_by_reason": dict(sorted(self.excluded_by_reason.items())),
        }


def clean_text(value: str) -> str:
    """앞뒤 공백을 떼고, 이어진 공백·줄바꿈을 한 칸으로 줄인다."""
    return " ".join(value.split())


def dart_document(key: str, payload: dict) -> Document | Exclusion:
    """DART 공시 목록의 한 건을 문서로 바꾼다. 바꿀 수 없으면 사유를 돌려준다."""
    values = {}
    for name in ("rcept_no", "rcept_dt", "stock_code", "corp_name", "report_nm"):
        value = payload.get(name)
        if not isinstance(value, str):
            return Exclusion("missing_field", name)
        values[name] = value
    if values["rcept_no"] != key:
        return Exclusion("key_mismatch", "저장한 키와 내용의 접수번호가 다릅니다")
    stock_code = values["stock_code"].strip()
    if not stock_code:
        return Exclusion("no_stock_code")  # 상장되지 않은 회사
    title = clean_text(values["report_nm"])
    if not title:
        return Exclusion("empty_title")
    corp_name = clean_text(values["corp_name"])
    if not corp_name:
        return Exclusion("empty_corp_name")
    try:
        pub_date = datetime.strptime(values["rcept_dt"], "%Y%m%d").date()
    except ValueError:
        return Exclusion("invalid_date", values["rcept_dt"][:20])
    try:
        return Document(doc_id=dart_doc_id(key), source="dart", stock_code=stock_code,
                        corp_name=corp_name, title=title, pub_date=pub_date)
    except InvalidDocument as error:
        return Exclusion("invalid_document", str(error)[:200])


# ── 뉴스 ──────────────────────────────────────────────────────────────────────

_NEWS_FIELDS = ("stock_code", "corp_name", "query", "title", "link", "published_at")
_BOLD_TAG = re.compile(r"</?b>")   # 네이버가 검색어에 붙여 주는 꾸밈 꼬리표. 다른 <…>는 제목의 글자다


def clean_news_title(value: str) -> str:
    """네이버가 붙인 꾸밈 글자(<b>, &quot; 등)를 떼고 공백을 정리한다. 제목의 글자는 바꾸지 않는다."""
    return clean_text(html.unescape(_BOLD_TAG.sub("", value)))


def _published_moment(text: str) -> datetime | None:
    """기사가 나온 시각. 읽을 수 없거나 시간대가 없으면 None."""
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def news_document(key: str, payload: dict) -> Document | Exclusion:
    """뉴스 검색 결과 한 건을 문서로 바꾼다. 바꿀 수 없으면 사유를 돌려준다.

    문서의 종목과 회사 이름은 그 기사를 찾아낸 검색의 것이다. 제목이 그 회사를 다루는지는 여기서 보지 않는다.
    """
    missing = next((name for name in _NEWS_FIELDS if not isinstance(payload.get(name), str)), None)
    if missing is not None:
        return Exclusion("missing_field", missing)
    code, link = payload["stock_code"], payload["link"]
    if key != f"{code}:{link}":
        return Exclusion("key_mismatch", "저장한 키와 내용의 종목·주소가 다릅니다")
    title = clean_news_title(payload["title"])
    if not title:
        return Exclusion("empty_title")
    corp_name = clean_text(payload["corp_name"])
    if not corp_name:
        return Exclusion("empty_corp_name")
    published = _published_moment(payload["published_at"])
    if published is None:
        return Exclusion("invalid_time", payload["published_at"][:40])
    published = published.astimezone(KST)   # 날짜와 시각은 한국 시간으로 적는다
    try:
        return Document(doc_id=news_doc_id(code, link), source="news", stock_code=code,
                        corp_name=corp_name, title=title,
                        pub_date=published.date(), pub_time=published.time())
    except InvalidDocument as error:
        return Exclusion("invalid_document", str(error)[:200])


# ── 원본 전체 ─────────────────────────────────────────────────────────────────

Converter = Callable[[str, dict], Document | Exclusion]

_CONVERTERS: dict[str, Converter] = {
    "dart": dart_document,
    "news": news_document,
}


def normalize(conn: sqlite3.Connection, raw_dir: Path, source: str) -> NormalizeResult:
    """그 출처의 원본을 모두 읽어 문서와 뺀 목록을 채운다.

    하루 치를 한 묶음으로 넣는다. 중간에 오류가 나면 그날 것은 들어가지 않는다.
    항상 원본 전체를 읽는다. 일부만 읽으면 건수 검사(원본 = 문서 + 뺀 것)를 할 수 없기 때문이다.
    없앤 규칙(RETIRED_REASONS)으로 빠져 있던 원본은 뺀 목록에서 지우고 문서로 넣는다.
    """
    if source not in _CONVERTERS:
        raise ValueError(f"정제 방법을 모르는 출처입니다: {source!r}")
    convert = _CONVERTERS[source]
    result = NormalizeResult()
    first_seen: set[str] = set()
    for day in raw_days(raw_dir, source):
        with transaction(conn):
            for record in iter_raw(raw_dir, source, day):
                result.raw_records += 1
                if record.key in first_seen:
                    # 원본 파일은 같은 내용을 두 번 쓰지 않으므로, 다시 나온 키는 내용이 바뀐 것이다.
                    result.later_versions += 1
                    continue
                first_seen.add(record.key)
                outcome = convert(record.key, record.payload)
                if isinstance(outcome, Document):
                    if release_excluded(conn, source, record.key, RETIRED_REASONS):
                        result.excluded_released += 1
                    if add_document(conn, outcome, record.key):
                        result.documents_new += 1
                    else:
                        result.documents_existing += 1
                else:
                    if add_excluded(conn, source, record.key, outcome.reason, outcome.detail):
                        result.excluded_new += 1
                    else:
                        result.excluded_existing += 1
                    result.excluded_by_reason[outcome.reason] += 1
    result.raw_keys = len(first_seen)
    return result
