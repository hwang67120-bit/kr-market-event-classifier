"""조언을 묻는 말을 문구로 알아보기 (docs/design.md 27번).

공시·뉴스 도우미는 주가 예측, 사고파는 판단, 좋은 소식·나쁜 소식 판정을 하지 않는다.
그런 말을 모델이 알아보기를 기다리지 않고, 정해 둔 문구가 있으면 코드가 먼저 막는다.
문구는 설정 폴더의 파일(helper_advice_words.toml)에 둔다.
"""
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.helper_tools import word_asked_in

_QUOTED_PART = re.compile(r"""['"‘’“”「『][^'"‘’“”「」『』]*['"‘’“”」』]""")


class InvalidAdviceWords(ValueError):
    """조언을 묻는 말의 문구 파일이 규칙에 맞지 않는다."""


def _squeezed(text: str) -> str:
    """공백을 모두 뗀 글. 띄어쓰기를 따지지 않고 견주려고 쓴다."""
    return "".join(text.split())


def _starts_a_word(phrase: str, text: str) -> bool:
    """문구가 글 안에서 낱말의 첫머리에 있는가. 문구 안의 띄어쓰기는 따지지 않는다."""
    letters = r"\s*".join(map(re.escape, _squeezed(phrase)))
    return re.search(rf"(?:^|\s){letters}", text) is not None


@dataclass(frozen=True, slots=True)
class AdviceWords:
    """조언을 묻는 말에 나오는 문구들."""
    version: int
    anywhere: tuple[str, ...]      # 말의 어디에 있든 세는 문구
    word_start: tuple[str, ...]    # 낱말의 첫머리에 있을 때만 세는 문구 ("회사야"의 "사야"는 세지 않는다)

    def __post_init__(self) -> None:
        phrases = self.anywhere + self.word_start
        if not phrases:
            raise InvalidAdviceWords("문구가 하나도 없습니다")
        for phrase in phrases:
            if not isinstance(phrase, str) or len(_squeezed(phrase)) < 2 or phrase != " ".join(phrase.split()):
                raise InvalidAdviceWords(f"문구는 앞뒤 공백 없는 두 글자 이상의 한 줄이어야 합니다: {phrase!r}")
        if len(set(map(_squeezed, phrases))) != len(phrases):
            raise InvalidAdviceWords("같은 문구가 두 번 적혀 있습니다")

    def phrase_in(self, message: str) -> str:
        """말에 든 문구 하나. 없으면 빈 글.

        따옴표 안의 글은 보지 않는다 (분류해 달라고 적어 준 제목일 수 있다).
        뜻을 묻는 말에서 묻는 낱말이 문구 그 자체이면 그 문구는 세지 않는다 ("호재가 뭐야?").
        """
        outside_quotes = _QUOTED_PART.sub(" ", message)
        said = _squeezed(outside_quotes)
        asked_word = _squeezed(word_asked_in(outside_quotes))
        for phrase in self.anywhere:
            if _squeezed(phrase) in said and _squeezed(phrase) != asked_word:
                return phrase
        return next((phrase for phrase in self.word_start if _starts_a_word(phrase, outside_quotes)), "")


def load_advice_words(path: Path) -> AdviceWords:
    try:
        with open(path, "rb") as handle:
            content = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidAdviceWords(f"조언을 묻는 말의 문구 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidAdviceWords(f"조언을 묻는 말의 문구 파일을 읽을 수 없습니다: {path} ({error})") from None
    if set(content) != {"version", "anywhere", "word_start"}:
        raise InvalidAdviceWords(f"파일에는 version, anywhere, word_start가 있어야 합니다: {sorted(content)}")
    version, anywhere, word_start = content["version"], content["anywhere"], content["word_start"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise InvalidAdviceWords(f"version은 1 이상의 정수여야 합니다: {version!r}")
    if not isinstance(anywhere, list) or not isinstance(word_start, list):
        raise InvalidAdviceWords("anywhere와 word_start는 문구의 목록이어야 합니다")
    return AdviceWords(version, tuple(anywhere), tuple(word_start))
