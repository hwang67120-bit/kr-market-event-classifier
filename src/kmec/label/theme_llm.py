"""테마 가르기: 제목 하나를 LLM에 물어 그 제목이 찾는 테마의 기사인지 가른다 (docs/design.md 18번).

묻는 방식은 둘이다.
- 칸 고르기: 묶음의 칸들과 "관계없음" 칸 가운데 하나를 고르게 한다. 설계가 고른 방식이다.
- 예/아니오: "이 제목이 찾는 테마의 기사인가"를 묻는다. 칸 고르기와 견주려고 둔 방식이다.

두 방식 모두 "정해 둔 답 가운데 하나를 고르게 하는 물음"(ChoiceQuestion)으로 만들어 같은 길로 묻는다.
프롬프트(모델에게 주는 지시문)는 configs/prompts/ 에 판 번호를 붙여 둔다.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.themes import UNRELATED_BUCKET, ThemeGroup
from kmec.label.llm import TITLE_SLOT, InvalidPrompt, LlmClient, prompt_fingerprint, read_prompt_file

YES, NO = "예", "아니오"
UNREADABLE = "(답을 읽지 못함)"   # 모델의 답을 읽을 수 없거나, 정해 둔 답이 아닐 때
ANSWER_FIELD = "answer"          # 모델의 답(JSON)에서 고른 답이 담기는 이름

# 지시문에서 채워지는 자리
BUCKETS_SLOT = "{buckets}"
UNRELATED_SLOT = "{unrelated}"
TARGET_SLOT = "{target}"
TARGET_DESCRIPTION_SLOT = "{target_description}"
SIBLINGS_SLOT = "{siblings}"
NO_SLOT = "{no}"

_SLOT = re.compile(r"\{[a-z_]+\}")


@dataclass(frozen=True, slots=True)
class ThemePrompt:
    version: int
    system: str   # 지시문. 채워질 자리가 있다
    user: str     # 물음. 제목이 들어갈 자리가 있다

    def __post_init__(self) -> None:
        if self.user.count(TITLE_SLOT) != 1 or TITLE_SLOT in self.system:
            raise InvalidPrompt(f"{TITLE_SLOT} 자리는 user에만 한 번 있어야 합니다")

    @property
    def fingerprint(self) -> str:
        """프롬프트 내용의 지문."""
        return prompt_fingerprint(self.system, self.user)


def load_theme_prompt(path: Path, expected_version: int) -> ThemePrompt:
    return ThemePrompt(*read_prompt_file(path, expected_version))


@dataclass(frozen=True, slots=True)
class ChoiceQuestion:
    """제목 하나를 두고, 정해 둔 답 가운데 하나를 고르게 하는 물음."""
    system: str                # 자리를 모두 채운 지시문
    user: str                  # 물음. 제목이 들어갈 자리가 있다
    choices: tuple[str, ...]   # 모델이 고를 수 있는 답
    kept_choice: str           # 모델이 이 답을 고르면 찾는 테마의 기사로 본다 (남긴다)


def _fill(system: str, values: dict[str, str]) -> str:
    """지시문의 자리를 채운다. 지시문에 있는 자리와 채울 자리가 꼭 같아야 한다."""
    found = set(_SLOT.findall(system))
    if found != set(values):
        raise InvalidPrompt(f"지시문의 자리가 맞지 않습니다: 있어야 하는 자리 {sorted(values)}, 있는 자리 {sorted(found)}")
    return _SLOT.sub(lambda slot: values[slot.group()], system)


def describe_buckets(group: ThemeGroup) -> str:
    """지시문에 끼워 넣는 칸 목록. 한 줄에 칸 하나: '- 이름: 테마 설명'."""
    return "\n".join(f"- {bucket.name}: {bucket.description}" for bucket in group.buckets)


def bucket_question(prompt: ThemePrompt, group: ThemeGroup, target: str) -> ChoiceQuestion:
    """칸 고르기 물음. 찾는 테마(target)의 칸을 고른 제목만 남긴다."""
    group.bucket(target)   # 묶음에 없는 테마면 여기서 오류
    system = _fill(prompt.system, {BUCKETS_SLOT: describe_buckets(group), UNRELATED_SLOT: UNRELATED_BUCKET})
    return ChoiceQuestion(system, prompt.user, group.choices, kept_choice=target)


def yes_no_question(prompt: ThemePrompt, group: ThemeGroup, target: str) -> ChoiceQuestion:
    """예/아니오 물음. "예"라고 답한 제목만 남긴다."""
    siblings = ", ".join(bucket.name for bucket in group.siblings_of(target))
    system = _fill(prompt.system, {TARGET_SLOT: target, SIBLINGS_SLOT: siblings, NO_SLOT: NO,
                                   TARGET_DESCRIPTION_SLOT: group.bucket(target).description})
    return ChoiceQuestion(system, prompt.user, (YES, NO), kept_choice=YES)


def answer_shape(choices: tuple[str, ...]) -> dict:
    """모델이 지켜야 하는 답의 모양(JSON 틀): 정해 둔 답 가운데 하나만 담는다."""
    return {
        "type": "object",
        "properties": {ANSWER_FIELD: {"type": "string", "enum": list(choices)}},
        "required": [ANSWER_FIELD],
    }


def read_choice(answer: str, choices: tuple[str, ...]) -> str:
    """모델의 답에서 고른 답을 읽는다. 읽을 수 없거나 정해 둔 답이 아니면 UNREADABLE."""
    try:
        data = json.loads(answer)
    except ValueError:
        return UNREADABLE
    choice = data.get(ANSWER_FIELD) if isinstance(data, dict) else None
    return choice if isinstance(choice, str) and choice in choices else UNREADABLE


def ask(client: LlmClient, question: ChoiceQuestion, title: str) -> str:
    """제목 하나를 묻고, 모델이 고른 답을 돌려준다. 읽지 못한 답은 UNREADABLE."""
    answer = client.answer(question.system, question.user.replace(TITLE_SLOT, title),
                           answer_shape(question.choices))
    return read_choice(answer, question.choices)
