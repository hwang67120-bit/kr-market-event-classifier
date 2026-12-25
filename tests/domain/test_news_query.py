"""말에서 조건 알아듣기. 아래 회사와 태그, 말은 모두 시험용으로 지어낸 것이다."""
from datetime import date
from pathlib import Path

import pytest
from tag_fixtures import TAG_SET

from kmec.domain.categories import load_categories
from kmec.domain.news_query import (
    ChatWords,
    DayRange,
    InvalidChatWords,
    InvalidDayRange,
    NewsQuery,
    days_between,
    has_wanted_tag,
    load_chat_words,
    read_query,
)
from kmec.domain.stocks import Stock, load_stocks
from kmec.domain.tags import Tag, load_tags

REPO_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = load_categories(REPO_ROOT / "configs" / "categories.toml")
TODAY = date(2026, 3, 10)
SUN = Stock("000001", "가나다빛", "가나다빛", aliases=("가빛",))       # 회사 이름에 태그의 낱말("빛")이 들어 있다
WIND = Stock("000002", "라마바", "라마바", lookalikes=("라마바증권",))
STOCKS = (SUN, WIND)
WORDS = ChatWords({"contract": ("공급계약", "수주"), "shareholder_return": ("배당금", "배당")},
                  frozenset({"뉴스", "소식", "알려줘", "관련", "만", "의", "랑"}))
ROOF, BLADE = Tag("빛", "지붕판"), Tag("바람", "날개")


def read(message: str) -> NewsQuery:
    return read_query(message, STOCKS, TAG_SET, WORDS, TODAY)


def day(days_back: int) -> date:
    return date.fromordinal(TODAY.toordinal() - days_back)


# ── 조건을 버리지 않는다 ──────────────────────────────────────────────────────

def test_every_kind_of_condition_is_kept_together():
    query = read("라마바 어제 날개 수주 소식만 알려줘")
    assert query.stocks == (WIND,)
    assert (query.days.first, query.days.last, query.days.said) == (day(1), day(1), "어제")
    assert (query.tags, query.events, query.rest) == (frozenset({BLADE}), ("contract",), "")
    assert query.has_condition


def test_words_that_are_not_conditions_are_left_out_even_with_particles():
    assert read("라마바 뉴스만").rest == "" and read("라마바의 소식들을 알려줘").rest == ""
    assert read("라마바 뉴스 있어?").rest == "있어"            # 군말 목록에 없는 말은 남는다


def test_words_not_understood_are_kept_as_the_rest_and_not_dropped():
    query = read("라마바 요즘 뜨는 이야기 알려줘")
    assert (query.stocks, query.rest) == ((WIND,), "요즘 뜨는 이야기")
    nothing = read("요즘 뜨는 이야기")
    assert not nothing.has_condition and nothing.rest == "요즘 뜨는 이야기"


# ── 찾는 종목 ─────────────────────────────────────────────────────────────────

def test_a_tag_word_inside_a_company_name_is_not_a_tag():
    query = read("가나다빛 소식")
    assert (query.stocks, query.tags) == ((SUN,), frozenset())
    assert read("가빛 지붕판 소식").tags == {ROOF}


def test_several_stocks_are_all_kept_and_a_lookalike_is_not_the_stock():
    assert read("가나다빛랑 라마바 소식").stocks == (SUN, WIND)
    assert read("라마바증권 소식").stocks == ()


# ── 날짜 ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("message, first, last, said", [
    ("오늘 뉴스", 0, 0, "오늘"), ("그제 뉴스", 2, 2, "그제"), ("그저께 뉴스", 2, 2, "그저께"),
    ("3일 전 뉴스", 3, 3, "3일 전"), ("최근 3일 뉴스", 2, 0, "최근 3일"), ("지난 7일간 뉴스", 6, 0, "지난 7일간"),
])
def test_day_words_are_counted_from_today(message, first, last, said):
    query = read(message)
    assert query.days == DayRange(day(first), day(last), said)
    assert query.rest == ""


def test_a_month_and_day_means_the_latest_such_day_not_after_today():
    assert read("3월 9일 뉴스").days == DayRange(date(2026, 3, 9), date(2026, 3, 9), "3월 9일")
    assert read("12월 18일 뉴스").days.first == date(2025, 12, 18)        # 올해의 그날이 아직 오지 않았다
    assert read("2월 30일 뉴스").days is None                              # 없는 날짜는 날짜로 보지 않는다
    assert date(2026, 3, 9) in read("3월 9일 뉴스").days and date(2026, 3, 8) not in read("3월 9일 뉴스").days


def test_only_the_first_day_word_is_used_and_the_other_is_left_as_not_understood():
    query = read("어제 그제 뉴스")
    assert query.days.said == "어제" and query.rest == "그제"


# ── 태그와 사건의 종류 ────────────────────────────────────────────────────────

def test_an_upper_word_beside_a_detail_word_does_not_add_a_second_tag():
    query = read("빛 지붕판 뉴스")
    assert (query.tags, query.rest) == (frozenset({ROOF}), "")
    assert read("바람 소식").tags == {Tag("바람")}


def test_the_longer_event_word_is_removed_whole():
    query = read("라마바 배당금 소식")
    assert (query.events, query.rest) == (("shareholder_return",), "")
    assert read("공급계약랑 배당 소식").events == ("contract", "shareholder_return")


def test_a_wanted_upper_matches_any_detail_under_it():
    assert has_wanted_tag(frozenset({Tag("빛")}), frozenset({ROOF}))
    assert has_wanted_tag(frozenset({ROOF, BLADE}), frozenset({BLADE}))       # 하나만 맞아도 된다
    assert not has_wanted_tag(frozenset({ROOF}), frozenset({Tag("빛", "들판")}))
    assert not has_wanted_tag(frozenset({ROOF}), frozenset({Tag("빛")}))       # 세부를 찾는데 상위만 붙은 것은 아니다
    assert not has_wanted_tag(frozenset({ROOF}), frozenset())


# ── 대화 낱말 설정 ────────────────────────────────────────────────────────────

WORDS_TEXT = '''
[events]
contract = ["수주", "계약"]
[fillers]
words = ["뉴스"]
'''


def load(tmp_path, text=WORDS_TEXT):
    path = tmp_path / "chat_words.toml"
    path.write_text(text, encoding="utf-8")
    return load_chat_words(path, CATEGORIES)


def test_chat_words_are_read(tmp_path):
    assert load(tmp_path) == ChatWords({"contract": ("수주", "계약")}, frozenset({"뉴스"}))


@pytest.mark.parametrize("wrong", [
    WORDS_TEXT.replace("contract", "no_such_event"),
    WORDS_TEXT.replace('["수주", "계약"]', "[]"),
    WORDS_TEXT.replace('["뉴스"]', '[" 뉴스"]'),
    WORDS_TEXT.replace('words = ["뉴스"]', 'words = ["뉴스"]\nmore = ["x"]'),
    WORDS_TEXT.split("[fillers]")[0],
    'events = 3\n[fillers]\nwords = ["뉴스"]\n',                        # 표가 아닌 값
    "이것은 toml이 아니다 [",
])
def test_wrong_chat_words_are_refused(tmp_path, wrong):
    with pytest.raises(InvalidChatWords):
        load(tmp_path, wrong)
    with pytest.raises(InvalidChatWords):
        load_chat_words(tmp_path / "none.toml", CATEGORIES)


# ── 저장소에 실제로 들어 있는 설정 ────────────────────────────────────────────

def real_query(message: str) -> NewsQuery:
    configs = REPO_ROOT / "configs"
    return read_query(message, load_stocks(configs / "stocks.toml"), load_tags(configs / "tags.toml"),
                      load_chat_words(configs / "chat_words.toml", CATEGORIES), date(2026, 12, 22))


@pytest.mark.parametrize("message, stock, tags, events, day_said", [
    ("삼성전자 HBM 수주", "삼성전자", {"반도체/HBM"}, ("contract",), None),
    ("삼성전자 배당금 소식", "삼성전자", set(), ("shareholder_return",), None),
    ("삼성전자 반도체 수주 뉴스만", "삼성전자", {"반도체"}, ("contract",), None),
    ("현대차 전기차 뉴스만", "현대자동차", {"자동차/전기차"}, (), None),
    ("삼성전자 어제 뉴스만", "삼성전자", set(), (), "어제"),
    ("LG엔솔 ESS 소식", "LG에너지솔루션", {"2차전지/ESS"}, (), None),
    ("어제 태양광 뉴스", None, {"에너지/태양광"}, (), "어제"),
])
def test_the_real_settings_keep_every_condition_of_these_messages(message, stock, tags, events, day_said):
    """말없이 버려지던 조건들이다 (docs/design.md 23번). 이제 모두 조건으로 남고, 남는 말이 없다."""
    query = real_query(message)
    assert [found.name for found in query.stocks] == ([stock] if stock else [])
    assert {str(tag) for tag in query.tags} == tags
    assert query.events == events
    assert (query.days.said if query.days else None) == day_said
    assert query.rest == ""


def test_the_real_company_names_do_not_turn_into_tags():
    for stock in load_stocks(REPO_ROOT / "configs" / "stocks.toml"):
        query = real_query(f"{stock.name} 소식")
        assert (query.tags, query.rest) == (frozenset(), ""), stock.name


# ── 손으로 준 날짜 ────────────────────────────────────────────────────────────

def test_no_days_given_is_no_condition():
    assert days_between(None, None) is None


def test_days_given_by_hand_include_both_ends():
    days = days_between(date(2026, 3, 5), date(2026, 3, 7))
    assert days == DayRange(date(2026, 3, 5), date(2026, 3, 7), "")
    assert [date(2026, 3, day) in days for day in (4, 5, 6, 7, 8)] == [False, True, True, True, False]
    assert date(2026, 3, 5) in days_between(date(2026, 3, 5), date(2026, 3, 5))      # 같은 날은 된다


def test_one_sided_days_bound_only_that_side():
    since, until = days_between(date(2026, 3, 5), None), days_between(None, date(2026, 3, 5))
    assert (since.first, since.last) == (date(2026, 3, 5), date.max)
    assert (until.first, until.last) == (date.min, date(2026, 3, 5))
    assert date(2026, 3, 4) not in since and date(2099, 1, 1) in since
    assert date(2026, 3, 6) not in until and date(1999, 1, 1) in until


def test_a_first_day_after_the_last_day_is_refused():
    with pytest.raises(InvalidDayRange):
        days_between(date(2026, 3, 8), date(2026, 3, 7))
