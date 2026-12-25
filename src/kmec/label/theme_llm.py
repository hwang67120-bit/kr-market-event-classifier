"""테마 가르기: 제목 하나를 LLM에 물어 그 제목이 찾는 테마의 기사인지 가른다 (docs/design.md 18번).

묻는 방식은 둘이다.
- 칸 고르기: 묶음의 칸들과 "관계없음" 칸 가운데 하나를 고르게 한다. 제목이 어느 칸으로 갈지는 이것으로 정한다.
- 예/아니오: "이 제목이 찾는 테마의 기사인가"를 묻는다. 테마 확인(ThemeConfirmer)이 이 물음을 쓴다.

두 방식 모두 "정해 둔 답 가운데 하나를 고르게 하는 물음"(ChoiceQuestion)으로 만들어 같은 길로 묻는다.
프롬프트(모델에게 주는 지시문)는 configs/prompts/ 에 판 번호를 붙여 둔다.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.themes import CONFIRMED, REJECTED, UNREAD_VERDICT, UNRELATED_BUCKET, ThemeGroup
from kmec.label.llm import (
    TITLE_SLOT,
    InvalidPrompt,
    LlmClient,
    labeler_name,
    prompt_fingerprint,
    read_prompt_file,
)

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


# ── 테마 확인 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class ThemeConfirmer:
    """테마 확인을 하는 것: 칸 고르기가 테마 칸으로 보낸 제목이 그 테마의 기사가 맞는지 한 번 더 묻는다.

    칸을 고른 모델과 다른 모델(확인하는 모델)에 묻는다. 모델마다 틀리는 제목이 달라서,
    둘 다 그 테마라고 한 제목만 남기려는 것이다 (docs/design.md 22번).
    """
    client: LlmClient                      # 확인하는 모델에 묻는 것
    theme_group: str                       # 묶음의 지문
    prompt: ThemePrompt                    # 예/아니오 프롬프트
    questions: dict[str, ChoiceQuestion]   # 테마 칸의 이름 → 그 테마를 두고 묻는 예/아니오 물음

    @property
    def name(self) -> str:
        """테마 확인을 저장할 때 확인한 쪽의 이름. 확인하는 모델이나 예/아니오 프롬프트 판이 바뀌면 이름도 바뀐다."""
        return confirmer_name(self.client.model, self.prompt.version)

    def verdict(self, title: str, bucket: str) -> str:
        """제목이 그 칸의 테마의 기사가 맞는지 묻고, 결과(CONFIRMED, REJECTED, UNREAD_VERDICT)를 돌려준다."""
        question = self.questions[bucket]
        said = ask(self.client, question, title)
        if said == UNREADABLE:
            return UNREAD_VERDICT
        return CONFIRMED if said == question.kept_choice else REJECTED


def confirmer_name(model: str, yes_no_prompt_version: int) -> str:
    """확인한 쪽의 이름. 라벨러 이름과 같은 꼴이고, 끝의 판은 예/아니오 프롬프트의 판이다."""
    return labeler_name(model, yes_no_prompt_version)


def make_confirmer(client: LlmClient, prompt: ThemePrompt, group: ThemeGroup) -> ThemeConfirmer:
    """묶음의 테마마다 예/아니오 물음을 만들어 둔다. 아직 Ollama에 묻지는 않는다."""
    questions = {name: yes_no_question(prompt, group, name) for name in group.names}
    return ThemeConfirmer(client, group.fingerprint, prompt, questions)
