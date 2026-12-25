"""뉴스를 찾는 조건: 사람이 말하듯 적은 것에서 알아들은 것 (docs/design.md 23번).

조건의 종류는 넷이다. 말에 든 낱말로 알아듣는다. 여기서는 LLM에 묻지 않는다.
- 찾는 종목: 종목 목록의 이름
- 날짜: "오늘", "어제", "그제", "3일 전", "12월 18일", "최근 3일"
- 태그: 태그 설정의 낱말 (kmec.domain.tags)
- 사건의 종류: 대화 낱말 설정의 낱말 (configs/chat_words.toml)

지키는 것: 알아들은 조건은 하나도 버리지 않는다. 조건으로 알아듣지 못한 말은 버리지 않고 rest에 남긴다.
그 말을 어떻게 할지(모델에 묻거나, 알아듣지 못했다고 밝히거나)는 대화(kmec.pipelines.news_chat)가 정한다.

종류가 다른 조건은 모두 맞아야 한다. 같은 종류 안에서는 하나만 맞으면 된다 (종목 둘을 말하면 둘 중 하나의 뉴스).
"""
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from kmec.domain.categories import CategorySet
from kmec.domain.stocks import Stock, find_named_stocks
from kmec.domain.tags import UPPER_ONLY, Tag, TagSet, uppers_of, word_pattern

_MAX_DAYS_BACK = 366   # "N일 전", "최근 N일"에서 받는 가장 큰 수
_PARTICLES = ("에서", "이나", "만", "을", "를", "은", "는", "이", "가", "도", "의", "에", "랑", "과", "와", "들")   # 낱말 뒤에 붙는 조사
_MAX_PARTICLES = 2   # 조사는 두 개까지 겹친 것만 뗀다 ("소식들을")
_EDGE_MARKS = "?!.,~\"'“”‘’()[]…·"   # 말의 끝에 붙는 부호. 낱말을 볼 때 떼고 본다


class InvalidChatWords(ValueError):
    """대화 낱말 설정이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class ChatWords:
    event_words: dict[str, tuple[str, ...]]   # 범주 키 → 그 사건의 종류를 가리키는 낱말
    fillers: frozenset[str]                   # 조건이 아닌 말


def _is_clean_word(word: object) -> bool:
    """앞뒤 빈칸이 없는, 비어 있지 않은 낱말인가."""
    return isinstance(word, str) and bool(word) and word.strip() == word


def load_chat_words(path: Path, categories: CategorySet) -> ChatWords:
    try:
        with open(path, "rb") as handle:
            content = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidChatWords(f"대화 낱말 설정 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidChatWords(f"대화 낱말 설정 파일을 읽을 수 없습니다: {path} ({error})") from None
    events, fillers = content.get("events"), content.get("fillers")
    if set(content) != {"events", "fillers"} or not isinstance(events, dict) or not isinstance(fillers, dict) \
            or set(fillers) != {"words"}:
        raise InvalidChatWords("대화 낱말 설정에는 [events]와 [fillers] words만 있어야 합니다")
    for name, words in {**events, "fillers": fillers["words"]}.items():
        if not isinstance(words, list) or not words or not all(_is_clean_word(word) for word in words):
            raise InvalidChatWords(f"{name}에는 앞뒤 빈칸이 없는 낱말이 하나 이상 있어야 합니다: {words!r}")
    unknown = sorted(key for key in content["events"] if key not in categories)
    if unknown:
        raise InvalidChatWords(f"범주 목록에 없는 사건의 종류입니다: {unknown}")
    event_words = {key: tuple(words) for key, words in content["events"].items()}
    return ChatWords(event_words, frozenset(content["fillers"]["words"]))


@dataclass(frozen=True, slots=True)
class DayRange:
    first: date
    last: date
    said: str   # 말에 적혀 있던 그대로. 예: "어제"

    def __contains__(self, day: object) -> bool:
        return isinstance(day, date) and self.first <= day <= self.last


class InvalidDayRange(ValueError):
    """첫날이 끝날보다 늦다."""


def days_between(first: date | None, last: date | None) -> DayRange | None:
    """첫날과 끝날을 손으로 준 날짜 조건. 둘 다 포함한다. 한쪽만 주면 그쪽만 막는다. 둘 다 없으면 조건이 아니다(None)."""
    if first is None and last is None:
        return None
    if first is not None and last is not None and first > last:
        raise InvalidDayRange(f"첫날이 끝날보다 늦습니다: {first} > {last}")
    return DayRange(first or date.min, last or date.max, said="")


@dataclass(frozen=True, slots=True)
class NewsQuery:
    stocks: tuple[Stock, ...] = ()        # 찾는 종목
    days: DayRange | None = None          # 날짜
    tags: frozenset[Tag] = frozenset()    # 태그
    events: tuple[str, ...] = ()          # 사건의 종류 (범주 키)
    rest: str = ""                        # 조건으로 알아듣지 못하고 남은 말

    @property
    def has_condition(self) -> bool:
        return bool(self.stocks or self.days or self.tags or self.events)


def has_wanted_tag(wanted: frozenset[Tag], tags: frozenset[Tag]) -> bool:
    """붙은 태그 가운데 찾는 태그가 하나라도 있는가. 상위 태그만 찾으면 그 아래 세부 태그가 붙은 것도 맞다."""
    wanted_uppers = {tag.upper for tag in wanted if tag.detail == UPPER_ONLY}
    return bool(wanted & tags) or bool(wanted_uppers & uppers_of(tags))


# ── 날짜 ──────────────────────────────────────────────────────────────────────

_DAY_WORDS = {"오늘": 0, "어제": 1, "그저께": 2, "그제": 2}
_DAYS_AGO = re.compile(r"(\d{1,3})\s*일\s*전")
_RECENT_DAYS = re.compile(r"(?:최근|지난)\s*(\d{1,3})\s*일(?:\s*(?:간|동안))?")
_MONTH_DAY = re.compile(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일")


def _day_of(month: int, day: int, today: date) -> date | None:
    """그 달 그 날짜. 올해의 그날이 아직 오지 않았으면 작년의 그날이다. 없는 날짜면 None."""
    try:
        found = date(today.year, month, day)
        return found if found <= today else date(today.year - 1, month, day)
    except ValueError:
        return None


def _find_days(text: str, today: date) -> tuple[DayRange | None, str]:
    """말에서 날짜를 찾고, 그 말을 뺀 나머지를 돌려준다. 날짜를 가리키는 말이 여럿이면 앞의 것 하나만 본다."""
    found: list[tuple[int, int, date, date]] = []      # (시작, 끝, 첫날, 끝날)
    for match in _RECENT_DAYS.finditer(text):
        days = int(match.group(1))
        if 1 <= days <= _MAX_DAYS_BACK:
            found.append((*match.span(), today - timedelta(days=days - 1), today))
    for match in _DAYS_AGO.finditer(text):
        days = int(match.group(1))
        if days <= _MAX_DAYS_BACK:
            found.append((*match.span(), today - timedelta(days=days), today - timedelta(days=days)))
    for match in _MONTH_DAY.finditer(text):
        day = _day_of(int(match.group(1)), int(match.group(2)), today)
        if day is not None:
            found.append((*match.span(), day, day))
    for word, days_back in _DAY_WORDS.items():
        place = text.find(word)
        if place >= 0:
            day = today - timedelta(days=days_back)
            found.append((place, place + len(word), day, day))
    if not found:
        return None, text
    start, end, first, last = min(found)
    return DayRange(first, last, text[start:end]), f"{text[:start]} {text[end:]}"


# ── 태그와 사건의 종류 ────────────────────────────────────────────────────────

def _words_naming(tag_set: TagSet, tag: Tag) -> tuple[str, ...]:
    """그 태그를 가리키는 낱말. 세부 태그면 상위 태그의 낱말도 함께다 ("반도체 HBM"의 "반도체"도 뺀다)."""
    upper = tag_set.upper(tag.upper)
    if tag.detail == UPPER_ONLY:
        return upper.words
    return (*tag_set.definition_of(tag).words, *upper.words)


def _without(text: str, words: Sequence[str]) -> str:
    """낱말들을 긴 것부터 말에서 뺀다. 긴 것부터 빼야 "배당금"에서 "배당"만 빠지고 "금"이 남는 일이 없다."""
    for word in sorted(words, key=len, reverse=True):
        text = word_pattern(word).sub(" ", text)
    return text


def _find_events(text: str, words: ChatWords) -> tuple[tuple[str, ...], str]:
    events = tuple(key for key, event_words in words.event_words.items()
                   if any(word_pattern(word).search(text) for word in event_words))
    return events, _without(text, [word for key in events for word in words.event_words[key]])


def _is_filler(word: str, fillers: frozenset[str]) -> bool:
    """조건이 아닌 말인가. 뒤에 조사가 붙은 것("뉴스만", "소식들을")도 조건이 아닌 말이다."""
    for _ in range(_MAX_PARTICLES + 1):
        if word in fillers:
            return True
        particle = next((particle for particle in _PARTICLES if word.endswith(particle)), None)
        if particle is None:
            return False
        word = word[:-len(particle)]
    return False


def _without_fillers(text: str, fillers: frozenset[str]) -> str:
    """조건이 아닌 말과 부호를 빼고 남은 말."""
    words = (raw.strip(_EDGE_MARKS) for raw in text.split())
    return " ".join(word for word in words if word and not _is_filler(word, fillers))


def read_query(message: str, stocks: Sequence[Stock], tag_set: TagSet, words: ChatWords,
               today: date) -> NewsQuery:
    """말에서 조건을 알아듣는다.

    종목 이름부터 뺀다. 회사 이름에 태그의 낱말이 들어 있는 일이 있어서다 (이름에 "에너지", "바이오"가 든 회사).
    """
    named = find_named_stocks(stocks, message)
    days, text = _find_days(named.rest, today)
    tags = tag_set.tags_named_in(text)
    text = _without(text, [word for tag in tags for word in _words_naming(tag_set, tag)])
    events, text = _find_events(text, words)
    return NewsQuery(named.stocks, days, tags, events, _without_fillers(text, words.fillers))
