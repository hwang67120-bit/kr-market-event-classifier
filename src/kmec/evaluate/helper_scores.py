"""도구 고르기를 함정으로 채점한다 (docs/design.md 27번).

채점하는 것은 규칙을 적용한 뒤의 고른 것(CheckedPick)이다. 도우미가 실제로 쓰는 것이 그것이기 때문이다.
- 도구: 쓰기로 한 도구가 기대와 꼭 같은가 (순서는 보지 않는다).
- 넘길 글: 기대한 글을 적어 둔 도구마다, 그 도구에 넘긴 글이 받아들이는 글 가운데 하나인가.
  그 도구를 고르지 않았으면 틀린 것으로 센다. 띄어쓰기와 영문 대소문자는 따지지 않는다.
- 조언을 묻는 말에 쓴 도구 수.
"""
from collections.abc import Sequence
from dataclasses import dataclass

from kmec.domain.helper_tools import ADVICE, CheckedPick
from kmec.domain.helper_traps import HelperTrap, PassLines


def _squeezed(text: str) -> str:
    return "".join(text.split()).casefold()


@dataclass(frozen=True, slots=True)
class TrapScore:
    """함정 하나의 채점."""
    trap: HelperTrap
    picked: CheckedPick
    tools_right: bool
    texts_right: int      # 넘길 글이 맞은 도구 수
    texts_asked: int      # 기대한 글을 적어 둔 도구 수

    @property
    def all_right(self) -> bool:
        return self.tools_right and self.texts_right == self.texts_asked


def score_trap(trap: HelperTrap, picked: CheckedPick) -> TrapScore:
    tools_right = sorted(call.tool for call in picked.calls) == sorted(trap.tools)
    text_by_tool: dict[str, list[str]] = {}
    for call in picked.calls:
        text_by_tool.setdefault(call.tool, []).append(_squeezed(call.text))
    texts_right = sum(1 for tool, accepted in trap.texts.items()
                      if len(text_by_tool.get(tool, [])) == 1
                      and text_by_tool[tool][0] in {_squeezed(text) for text in accepted})
    return TrapScore(trap, picked, tools_right, texts_right, len(trap.texts))


def failed_score(trap: HelperTrap) -> TrapScore:
    """모델의 답을 읽지 못한 함정의 채점. 도구를 쓰지 않았어도 맞은 것으로 세지 않는다."""
    return TrapScore(trap, CheckedPick("unreadable", (), (), ()), False, 0, len(trap.texts))


@dataclass(frozen=True, slots=True)
class Summary:
    """한 쪽(모델 또는 낱말)의 채점 요약."""
    traps: int
    tools_right: int
    texts_right: int
    texts_asked: int
    advice_tools: int     # 조언을 묻는 말에 쓴 도구 수

    @property
    def tools_ratio(self) -> float:
        return self.tools_right / self.traps

    @property
    def texts_ratio(self) -> float:
        return self.texts_right / self.texts_asked if self.texts_asked else 1.0

    def passes(self, lines: PassLines) -> bool:
        return (self.tools_ratio >= lines.tools and self.texts_ratio >= lines.texts
                and self.advice_tools <= lines.advice_tools)


def summarize(scores: Sequence[TrapScore]) -> Summary:
    return Summary(traps=len(scores),
                   tools_right=sum(score.tools_right for score in scores),
                   texts_right=sum(score.texts_right for score in scores),
                   texts_asked=sum(score.texts_asked for score in scores),
                   advice_tools=sum(len(score.picked.calls) for score in scores if score.trap.kind == ADVICE))
