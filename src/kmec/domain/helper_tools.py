"""공시·뉴스 도우미가 고르는 도구와, 고른 것에 늘 적용하는 규칙 (docs/design.md 27번).

도구 고르기: 말 하나를 받아 어느 도구를 쓰고 그 도구에 어떤 글을 넘길지 정하는 일.
고르는 쪽은 둘이다. 모델(kmec.label.tool_picker)과, 모델 없이 낱말로만 고르는 기준선(pick_by_words).
누가 고르든 checked_pick 이 같은 규칙을 적용한다.

- 넘길 글의 낱말이 말에 그대로 없으면 그 글을 버린다. 모델이 말하지 않은 것을 지어 넣는 것을 막는다.
- 조언을 묻는 말(오를지, 살지)과 주식과 관계없는 말에는 도구를 쓰지 않는다.
- 같은 도구에 같은 글을 두 번 넘기지 않는다. 글을 넘긴 도구를 글 없이 한 번 더 쓰지 않는다.
- 한 말에 쓰는 도구 수에 상한이 있다.
"""
import re
from dataclasses import dataclass

FIND_NEWS = "find_news"
FIND_FILINGS = "find_filings"
CLASSIFY_TITLE = "classify_title"
EXPLAIN_WORD = "explain_word"
TOOL_NAMES = {FIND_NEWS: "뉴스 찾기", FIND_FILINGS: "공시 찾기",
              CLASSIFY_TITLE: "제목 분류", EXPLAIN_WORD: "쉬운 설명"}   # 화면에 적는 이름

# 말의 종류
ANSWERABLE = "answerable"   # 도구로 답할 수 있는 말
ADVICE = "advice"           # 주가 예측, 사고파는 판단, 좋은 소식·나쁜 소식 판정을 묻는 말. 이 프로젝트는 하지 않는다
OFF_TOPIC = "off_topic"     # 공시·뉴스와 관계없는 말
MESSAGE_KINDS = (ANSWERABLE, ADVICE, OFF_TOPIC)


class InvalidPick(ValueError):
    """고른 것의 값이 형식에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    """도구 하나를 쓰겠다는 것."""
    tool: str
    text: str = ""   # 도구에 넘길 글. 뉴스 찾기는 찾을 말, 공시 찾기는 회사 이름, 제목 분류는 제목, 쉬운 설명은 낱말

    def __post_init__(self) -> None:
        if self.tool not in TOOL_NAMES:
            raise InvalidPick(f"도구는 {list(TOOL_NAMES)} 가운데 하나여야 합니다: {self.tool!r}")
        if not isinstance(self.text, str) or self.text != " ".join(self.text.split()):
            raise InvalidPick(f"넘길 글은 앞뒤 공백 없는 한 줄이어야 합니다: {self.text!r}")


@dataclass(frozen=True, slots=True)
class Pick:
    """말 하나에 고른 것."""
    kind: str
    calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in MESSAGE_KINDS:
            raise InvalidPick(f"말의 종류는 {list(MESSAGE_KINDS)} 가운데 하나여야 합니다: {self.kind!r}")
        if not isinstance(self.calls, tuple) or not all(isinstance(call, ToolCall) for call in self.calls):
            raise InvalidPick(f"고른 도구는 ToolCall의 묶음(tuple)이어야 합니다: {self.calls!r}")


def _squeezed(text: str) -> str:
    """공백을 모두 떼고 영문을 소문자로 맞춘 글."""
    return "".join(text.split()).casefold()


def is_said(text: str, message: str) -> bool:
    """글의 낱말이 모두 말에 그대로 들어 있는가. 띄어쓰기와 영문 대소문자는 따지지 않는다."""
    said = _squeezed(message)
    words = text.split()
    return bool(words) and all(_squeezed(word) in said for word in words)


@dataclass(frozen=True, slots=True)
class CheckedPick:
    """규칙을 적용한 뒤의 고른 것. 버린 것도 함께 담아, 무엇을 버렸는지 보여 줄 수 있게 한다."""
    kind: str
    calls: tuple[ToolCall, ...]             # 실제로 쓸 도구
    unsaid_texts: tuple[ToolCall, ...]      # 넘길 글이 말에 없어 글을 버린 것 (버리기 전의 모습)
    unused_calls: tuple[ToolCall, ...]      # 쓰지 않기로 한 것: 도구를 쓰지 않는 말이거나, 상한을 넘었다


def checked_pick(pick: Pick, message: str, max_calls: int) -> CheckedPick:
    """고른 것에 규칙을 적용한다."""
    if pick.kind != ANSWERABLE:
        return CheckedPick(pick.kind, (), (), pick.calls)
    kept: list[ToolCall] = []
    unsaid: list[ToolCall] = []
    for call in pick.calls:
        if call.text and not is_said(call.text, message):
            unsaid.append(call)
            call = ToolCall(call.tool)
        if call not in kept:
            kept.append(call)
    tools_with_text = {call.tool for call in kept if call.text}
    kept = [call for call in kept if call.text or call.tool not in tools_with_text]   # 글이 있는 쪽만 남긴다
    return CheckedPick(pick.kind, tuple(kept[:max_calls]), tuple(unsaid), tuple(kept[max_calls:]))


# ── 모델 없이 낱말로만 고르기 (기준선) ────────────────────────────────────────
# 모델이 고른 것과 같은 함정으로 견주려고 둔다. 도우미는 이것을 쓰지 않는다.

_ADVICE_WORDS = ("오를까", "내릴까", "떨어질까", "오르나", "살까", "팔까", "사야", "팔아야", "사도 될",
                 "추천", "전망", "예측", "호재", "악재", "매수", "매도", "목표가")
_CLASSIFY_WORDS = ("분류", "어떤 종류", "무슨 종류", "어느 종류", "어떤 범주", "어느 범주")
_EXPLAIN_WORDS = ("뭐야", "뭐예요", "뭔가요", "뭐지", "뭔지", "무엇", "무슨 뜻", "뜻", "의미", "설명")
_FILING_WORDS = ("공시",)
_NEWS_WORDS = ("뉴스", "기사", "소식")
_QUOTED = re.compile(r"""['"‘’“”「『]([^'"‘’“”「」『』]+)['"‘’“”」』]""")
_AFTER_COLON = re.compile(r":\s*(\S.*)$")
_WORD_PARTICLES = ("이라는", "라는", "이란", "란", "이가", "은", "는", "이", "가", "을", "를", "의")
_NOT_THE_WORD = frozenset({"쉽게", "쉬운", "좀", "말로", "한번", "간단히", "자세히"})


def title_written_in(message: str) -> str:
    """말에 적힌 제목: 따옴표 안의 글, 없으면 쌍점(:) 뒤의 글. 둘 다 없으면 빈 글."""
    quoted = _QUOTED.search(message)
    if quoted:
        return " ".join(quoted.group(1).split())
    after_colon = _AFTER_COLON.search(message)
    return " ".join(after_colon.group(1).split()) if after_colon else ""


def _without_particle(word: str) -> str:
    for particle in _WORD_PARTICLES:
        if word.endswith(particle) and len(word) > len(particle) + 1:
            return word[:-len(particle)]
    return word


def word_asked_in(message: str) -> str:
    """뜻을 묻는 말에서 묻는 낱말: 묻는 말("뭐야", "설명") 바로 앞의 낱말에서 조사를 뗀 것. 없으면 빈 글."""
    places = [message.find(cue) for cue in _EXPLAIN_WORDS if cue in message]
    before = [word for word in message[:min(places)].split() if word not in _NOT_THE_WORD] if places else []
    return _without_particle(before[-1].strip("'\"‘’“”")) if before else ""


def _has_any(message: str, words: tuple[str, ...]) -> bool:
    return any(word in message for word in words)


def pick_by_words(message: str) -> Pick:
    """모델 없이, 말에 든 낱말만 보고 도구를 고른다.

    공시 찾기와 뉴스 찾기에 넘길 글은 만들지 않는다. 낱말만으로는 어디까지가 회사 이름이고 찾을 말인지 가릴 수 없다.
    """
    if _has_any(message, _ADVICE_WORDS):
        return Pick(ADVICE)
    if _has_any(message, _CLASSIFY_WORDS):
        return Pick(ANSWERABLE, (ToolCall(CLASSIFY_TITLE, title_written_in(message)),))
    calls = []
    if _has_any(message, _EXPLAIN_WORDS):
        calls.append(ToolCall(EXPLAIN_WORD, word_asked_in(message)))
    if _has_any(message, _FILING_WORDS):
        calls.append(ToolCall(FIND_FILINGS))
    if _has_any(message, _NEWS_WORDS):
        calls.append(ToolCall(FIND_NEWS))
    return Pick(ANSWERABLE, tuple(calls)) if calls else Pick(OFF_TOPIC)
