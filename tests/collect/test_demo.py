"""견본 공시 파일과 견본 수집기의 시험."""
import re
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from kmec.collect.demo import DemoDartClient, InvalidDemoFilings, load_demo_filings
from kmec.collect.normalize import Exclusion, dart_document
from kmec.domain.categories import load_categories
from kmec.domain.document import Document
from kmec.label.rules import load_rules

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
REAL_FILE = CONFIGS / "demo_filings.toml"
FIRST_DAY, LAST_DAY = date(2026, 12, 7), date(2026, 12, 11)

VALID = """
companies = [
  { name = "하나", stock_code = "DEMO01", corp_code = "99000001", market = "Y" },
  { name = "두나", stock_code = "",       corp_code = "99000002", market = "K" },
]
filings = [
  { no = 1, day = 2026-01-02, company = "하나", title = "첫 공시" },
  { no = 2, day = 2026-01-02, company = "두나", title = "둘째 공시" },
  { no = 3, day = 2026-01-05, company = "하나", title = "셋째 공시" },
]
"""


def write(tmp_path, text):
    path = tmp_path / "demo_filings.toml"
    path.write_text(text, encoding="utf-8")
    return path


def all_items(filings):
    return [item for items in filings.by_day_and_market.values() for item in items]


# ── 파일 읽기 ─────────────────────────────────────────────────────────────────

def test_items_have_the_shape_of_a_dart_filing(tmp_path):
    filings = load_demo_filings(write(tmp_path, VALID))
    assert filings.on(date(2026, 1, 2), "Y") == ({
        "corp_cls": "Y", "corp_name": "하나", "corp_code": "99000001", "stock_code": "DEMO01",
        "report_nm": "첫 공시", "rcept_no": "20260102000001", "flr_nm": "하나",
        "rcept_dt": "20260102", "rm": "",
    },)


def test_filings_are_grouped_by_day_and_market(tmp_path):
    filings = load_demo_filings(write(tmp_path, VALID))
    assert [item["rcept_no"] for item in filings.on(date(2026, 1, 2), "K")] == ["20260102000002"]
    assert [item["rcept_no"] for item in filings.on(date(2026, 1, 5), "Y")] == ["20260105000003"]
    assert filings.on(date(2026, 1, 5), "K") == ()
    assert filings.on(date(2026, 1, 3), "Y") == ()
    assert (filings.first_day, filings.last_day, filings.total) == (date(2026, 1, 2), date(2026, 1, 5), 3)


@pytest.mark.parametrize("before, after", [
    ('filings = [', 'extra = 1\nfilings = ['),                                    # 모르는 항목
    ('market = "Y"', 'market = "E"'),                                             # 받지 않는 시장
    ('corp_code = "99000001"', 'corp_code = "9900001"'),                          # 7자리
    ('name = "두나"', 'name = "하나"'),                                           # 같은 회사 두 번
    ('name = "하나", stock_code = "DEMO01"', 'name = " ", stock_code = "DEMO01"'),  # 빈 회사 이름
    ('stock_code = "",      ', 'stock_code = 5,'),                                # 글자가 아닌 종목 코드
    ('market = "K" },', 'market = "K", note = "x" },'),                           # 회사에 모르는 칸
    ('no = 2,', 'no = 1,'),                                                       # 겹치는 no
    ('no = 3,', 'no = 0,'),                                                       # 범위 밖
    ('no = 3,', 'no = 1000000,'),                                                 # 6자리를 넘음
    ('no = 3,', 'no = true,'),                                                    # 참·거짓
    ('day = 2026-01-05', 'day = "2026-01-05"'),                                   # 날짜가 아닌 글자
    ('day = 2026-01-05', 'day = 2026-01-05T09:00:00'),                            # 시각이 붙음
    ('title = "셋째 공시"', 'title = "  "'),                                      # 빈 제목
    ('company = "하나", title = "셋째 공시"', 'company = "세나", title = "셋째 공시"'),  # 없는 회사
    ('company = "하나", title = "셋째 공시"', 'company = "하나"'),                # 빠진 칸
])
def test_invalid_files_are_rejected(tmp_path, before, after):
    assert before in VALID
    with pytest.raises(InvalidDemoFilings):
        load_demo_filings(write(tmp_path, VALID.replace(before, after, 1)))


@pytest.mark.parametrize("text", [
    'companies = []\nfilings = []',
    'filings = [ { no = 1, day = 2026-01-02, company = "하나", title = "x" } ]',
    'companies = [ { name = "하나", stock_code = "A", corp_code = "99000001", market = "Y" } ]',
    'companies = [ { name = "하나", stock_code = "A", corp_code = "99000001", market = "Y" } ]\nfilings = []',
])
def test_empty_or_missing_lists_are_rejected(tmp_path, text):
    with pytest.raises(InvalidDemoFilings):
        load_demo_filings(write(tmp_path, text))


# ── 견본 수집기 ───────────────────────────────────────────────────────────────

def test_client_returns_one_day_of_one_market(tmp_path):
    client = DemoDartClient(load_demo_filings(write(tmp_path, VALID)))
    result = client.fetch_day(date(2026, 1, 2), "Y")
    assert [item["report_nm"] for item in result.items] == ["첫 공시"]
    assert result.reported_total == 1


def test_client_returns_nothing_for_a_day_without_filings(tmp_path):
    client = DemoDartClient(load_demo_filings(write(tmp_path, VALID)))
    result = client.fetch_day(date(2026, 1, 3), "Y")
    assert (result.items, result.reported_total) == ((), 0)


def test_client_counts_requests(tmp_path):
    client = DemoDartClient(load_demo_filings(write(tmp_path, VALID)))
    assert client.requests_made == 0
    client.fetch_day(date(2026, 1, 2), "Y")
    client.fetch_day(date(2026, 1, 3), "K")
    assert client.requests_made == 2


# ── 저장소에 올린 실제 견본 파일 ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def real():
    return load_demo_filings(REAL_FILE)


def test_real_file_covers_one_week(real):
    assert (real.first_day, real.last_day, real.total) == (FIRST_DAY, LAST_DAY, 40)
    assert {market for _, market in real.by_day_and_market} == {"Y", "K"}


def test_real_file_has_unique_receipt_numbers_matching_their_day(real):
    items = all_items(real)
    numbers = [item["rcept_no"] for item in items]
    assert len(set(numbers)) == len(numbers)
    for item in items:
        assert re.fullmatch(r"[0-9]{14}", item["rcept_no"])
        assert item["rcept_no"].startswith(item["rcept_dt"])


def test_real_file_uses_made_up_stock_codes_only(real):
    """실제 종목 코드(숫자 6자리)와 겹치지 않게, 견본의 종목 코드는 DEMO로 시작한다."""
    codes = {item["stock_code"] for item in all_items(real)}
    assert codes - {""} == {f"DEMO0{n}" for n in range(1, 8)}


def test_real_file_becomes_documents_except_the_deliberate_exclusions(real):
    converted = [dart_document(item["rcept_no"], item) for item in all_items(real)]
    documents = [one for one in converted if isinstance(one, Document)]
    exclusions = [one for one in converted if isinstance(one, Exclusion)]
    assert len(documents) == 38
    assert [exclusion.reason for exclusion in exclusions] == ["no_stock_code", "no_stock_code"]


def test_real_file_shows_every_category_under_the_real_rules(real):
    """화면에 빈 범주가 없도록, 견본에는 범주마다 한 건 이상이 있어야 한다."""
    categories = load_categories(CONFIGS / "categories.toml")
    rules = load_rules(CONFIGS / "label_rules.toml", categories)
    converted = [dart_document(item["rcept_no"], item) for item in all_items(real)]
    found = Counter(rules.match(one.title).category for one in converted if isinstance(one, Document))
    assert dict(found) == {
        "legal": 3, "earnings": 4, "contract": 5, "financing": 4, "mna": 3,
        "shareholder_return": 5, "ownership": 5, "management": 3, "other": 6,
    }
    assert set(found) == set(categories.keys)
