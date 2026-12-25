"""도구 고르기를 모델에 묻는 곳 (docs/design.md 27번).

모델이 하는 일은 "어느 도구를 쓰고 어떤 글을 넘길지" 고르는 것뿐이다. 답의 글을 쓰게 하지 않는다.
고른 것은 kmec.domain.helper_tools.checked_pick 이 한 번 더 거른다 (말에 없는 글은 버린다).
"""
import json
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.helper_tools import MESSAGE_KINDS, TOOL_NAMES, InvalidPick, Pick, ToolCall
from kmec.label.llm import InvalidPrompt, LlmClient, prompt_fingerprint, read_prompt_file

MESSAGE_SLOT = "{message}"
KIND_FIELD = "kind"      # 모델의 답(JSON)에서 말의 종류가 담기는 이름
CALLS_FIELD = "calls"    # 고른 도구들
TOOL_FIELD = "tool"
TEXT_FIELD = "text"
_MAX_QUOTED_ANSWER_CHARS = 200


class UnreadablePick(ValueError):
    """모델의 답을 고른 것으로 읽을 수 없다."""


@dataclass(frozen=True, slots=True)
class PickPrompt:
    """도구 고르기 프롬프트(모델에 주는 지시문)."""
    version: int
    system: str
    user: str

    def __post_init__(self) -> None:
        if not self.system.strip():
            raise InvalidPrompt("도구 고르기 프롬프트의 system이 비어 있습니다")
        if self.user.count(MESSAGE_SLOT) != 1 or MESSAGE_SLOT in self.system:
            raise InvalidPrompt(f"도구 고르기 프롬프트는 user에만, 꼭 한 번 {MESSAGE_SLOT}을 적어야 합니다")

    @property
    def fingerprint(self) -> str:
        return prompt_fingerprint(self.system, self.user)

    def user_text(self, message: str) -> str:
        return self.user.replace(MESSAGE_SLOT, message)


def load_pick_prompt(path: Path, expected_version: int) -> PickPrompt:
    return PickPrompt(*read_prompt_file(path, expected_version))


def pick_answer_shape() -> dict:
    """모델이 답할 모양: 말의 종류 하나와, 고른 도구의 목록(도구 이름과 넘길 글)."""
    call = {"type": "object",
            "properties": {TOOL_FIELD: {"type": "string", "enum": list(TOOL_NAMES)},
                           TEXT_FIELD: {"type": "string"}},
            "required": [TOOL_FIELD, TEXT_FIELD]}
    return {"type": "object",
            "properties": {KIND_FIELD: {"type": "string", "enum": list(MESSAGE_KINDS)},
                           CALLS_FIELD: {"type": "array", "items": call}},
            "required": [KIND_FIELD, CALLS_FIELD]}


def _tool_call(entry: object) -> ToolCall:
    if not isinstance(entry, dict) or not isinstance(entry.get(TEXT_FIELD), str):
        raise InvalidPick(f"고른 도구 하나가 도구 이름과 넘길 글의 묶음이 아닙니다: {entry!r}")
    return ToolCall(entry.get(TOOL_FIELD), " ".join(entry[TEXT_FIELD].split()))


def read_pick(answer: str) -> Pick:
    """모델이 쓴 답의 원문을 고른 것으로 읽는다. 정한 모양이 아니면 UnreadablePick."""
    try:
        said = json.loads(answer)
        if not isinstance(said, dict) or not isinstance(said.get(CALLS_FIELD), list):
            raise InvalidPick("말의 종류와 고른 도구의 묶음이 아닙니다")
        return Pick(said.get(KIND_FIELD), tuple(_tool_call(entry) for entry in said[CALLS_FIELD]))
    except (ValueError, TypeError) as error:    # JSON이 아님(ValueError), 형식에 안 맞음(InvalidPick), 못 쓰는 값(TypeError)
        raise UnreadablePick(f"모델의 답을 읽지 못했습니다 ({error}): "
                             f"{answer[:_MAX_QUOTED_ANSWER_CHARS]!r}") from None


@dataclass(frozen=True, slots=True)
class LlmToolPicker:
    """모델에 물어 도구를 고르는 것."""
    client: LlmClient
    prompt: PickPrompt

    def pick(self, message: str) -> Pick:
        return read_pick(self.client.answer(self.prompt.system, self.prompt.user_text(message), pick_answer_shape()))
