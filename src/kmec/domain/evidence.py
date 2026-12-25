"""분류 근거: 라벨 한 건이 왜 그 범주가 됐는지를, 화면에 보일 모양으로 적은 것 (docs/design.md 26번).

규칙이 붙인 라벨도, LLM이 붙인 라벨도 이 한 가지 모양으로 보여 준다.

- 근거 낱말(terms): 범주를 정하게 한 낱말. 규칙 파일에 적힌 그대로다. LLM 라벨에는 없다.
- 근거 문구(phrases): 제목에서 근거가 된 자리의 글자. 제목에 있는 글자 그대로여야 한다.
  화면이 제목에서 이 글자를 찾아 눈에 띄게 칠한다.
- 이유(reason): 왜 그 범주인지 한 문장.
- 덧붙이는 말(notes): 근거를 다루다 뺀 것이 있으면 무엇을 왜 뺐는지. 없으면 비어 있다.
  예: 모델이 근거로 든 말이 제목에 없어서 뺐다.
"""
from dataclasses import dataclass

MAX_REASON_CHARS = 200   # 이유의 최대 길이. 한두 문장이 들어가는 길이다


class InvalidEvidence(ValueError):
    """분류 근거의 값이 형식에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Evidence:
    reason: str
    terms: tuple[str, ...] = ()
    phrases: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_one_line(self.reason, "이유")
        if len(self.reason) > MAX_REASON_CHARS:
            raise InvalidEvidence(f"이유는 {MAX_REASON_CHARS}자를 넘지 않아야 합니다 ({len(self.reason)}자)")
        for name, values in (("근거 낱말", self.terms), ("근거 문구", self.phrases), ("덧붙이는 말", self.notes)):
            if not isinstance(values, tuple):
                raise InvalidEvidence(f"{name}은(는) 묶음(tuple)이어야 합니다: {values!r}")
            for value in values:
                _require_one_line(value, name)


def _require_one_line(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or "\n" in value:
        raise InvalidEvidence(f"{name}은(는) 비어 있지 않은 한 줄이어야 합니다: {value!r}")


def find_in_title(title: str, wanted: str) -> str | None:
    """제목에서 wanted 가 있는 자리의 글자를 그대로 돌려준다. 없으면 None.

    공백은 무시하고 찾는다. 제목이 "유상 증자 결정"이고 wanted 가 "유상증자"면 "유상 증자"를 돌려준다.
    돌려주는 글자는 언제나 제목의 한 부분이다. 근거 문구를 지어내지 않으려는 것이다.
    """
    solid = [(position, char) for position, char in enumerate(title) if not char.isspace()]
    target = "".join(wanted.split())
    start = "".join(char for _, char in solid).find(target) if target else -1
    if start < 0:
        return None
    first, last = solid[start][0], solid[start + len(target) - 1][0]
    return title[first:last + 1]
