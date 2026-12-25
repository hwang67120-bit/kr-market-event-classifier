"""태그 붙이기: 뉴스 제목 하나에 태그를 붙인다. LLM에 묻거나, 제목에 든 낱말만 본다 (docs/design.md 23번, 24번).

태그는 제목이 다루는 산업과 주제에 붙이는 이름표다 (kmec.domain.tags). 제목 하나에 여러 개가 붙을 수 있다.

물음의 종류는 셋이다 (Asking).
- 하나 고르기: 태그 가운데 하나를 고르거나 "해당 없음"을 고르게 한다.
- 모두 고르기: 태그 가운데 맞는 것을 모두 고르게 한다.
- 예/아니오: 태그 하나를 두고, 제목이 그 태그의 기사인지 묻는다.

붙이는 방식은 여섯이다 (METHODS). A~D와 F는 위의 물음을 섞어 쓰고, E는 묻지 않는다. 어느 방식이 나은지는 같은 정답으로 견주어 잰다.
- A: 모든 세부 태그 가운데 하나를 한 번에 고른다.
- B: 상위 태그 하나를 고르고, 그 아래에서 세부 태그 하나를 고른다.
- C: 상위 태그를 모두 고르고, 고른 상위 태그마다 세부 태그를 모두 고른다.
- D: 제목에 든 낱말로 후보 태그를 뽑고, 후보마다 예/아니오로 확인한다.
- E: 제목에 든 낱말이 가리키는 태그를 그대로 붙인다. LLM에 묻지 않는다.
- F: B와 D를 둘 다 하고, 어느 한쪽이라도 붙인 태그를 모두 붙인다.

낱말은 configs/tags.toml 에 태그마다 적어 둔다. D, E, F는 낱말을 고치면 붙는 태그가 달라진다.
프롬프트(모델에게 주는 지시문)는 configs/prompts/tag_p<판>.toml 에 둔다.
"""
import json
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kmec.domain.tags import TAG_METHODS, UPPER_ONLY, Tag, TagSet, merged_tags
from kmec.label.llm import TITLE_SLOT, InvalidPrompt, LlmClient, labeler_name, prompt_fingerprint
from kmec.label.theme_llm import NO, UNREADABLE, YES, answer_shape, read_choice

NONE_CHOICE = "해당 없음"     # 하나 고르기에서, 어느 태그도 맞지 않을 때 고르는 답
ANSWERS_FIELD = "answers"     # 모두 고르기에서, 모델의 답(JSON)에 고른 태그들이 담기는 이름

# 물음에서 채워지는 자리
CHOICES_SLOT = "{choices}"
NONE_SLOT = "{none}"
TAG_SLOT = "{tag}"
DESCRIPTION_SLOT = "{description}"
YES_SLOT = "{yes}"
NO_SLOT = "{no}"

_QUESTION_KINDS = ("pick_one", "pick_many", "yes_no")


class Choice(Protocol):
    """고를 수 있는 태그 하나. 상위 태그와 세부 태그가 모두 이 모양이다."""
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class QuestionText:
    system: str   # 지시문. 물음의 종류마다 늘 같다
    user: str     # 물음. 태그와 제목이 들어갈 자리가 있다


@dataclass(frozen=True, slots=True)
class TagPrompt:
    version: int
    pick_one: QuestionText
    pick_many: QuestionText
    yes_no: QuestionText

    def __post_init__(self) -> None:
        for kind in _QUESTION_KINDS:
            text = getattr(self, kind)
            if text.user.count(TITLE_SLOT) != 1 or TITLE_SLOT in text.system:
                raise InvalidPrompt(f"{kind}: {TITLE_SLOT} 자리는 user에만 한 번 있어야 합니다")
        for kind, slots in (("pick_one", (CHOICES_SLOT, NONE_SLOT)), ("pick_many", (CHOICES_SLOT,)),
                            ("yes_no", (TAG_SLOT, DESCRIPTION_SLOT))):
            missing = [slot for slot in slots if getattr(self, kind).user.count(slot) != 1]
            if missing:
                raise InvalidPrompt(f"{kind}: user에 {missing} 자리가 한 번씩 있어야 합니다")

    @property
    def fingerprint(self) -> str:
        """프롬프트 내용의 지문. 세 물음 가운데 하나라도 고치면 달라진다."""
        texts = [getattr(self, kind) for kind in _QUESTION_KINDS]
        return prompt_fingerprint("\n".join(text.system for text in texts), "\n".join(text.user for text in texts))


def load_tag_prompt(path: Path, expected_version: int) -> TagPrompt:
    """태그 붙이기 프롬프트 파일을 읽는다. 파일 안의 판이 기대한 판(파일 이름의 판)과 다르면 오류."""
    try:
        with open(path, "rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidPrompt(f"프롬프트 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidPrompt(f"프롬프트 파일을 읽을 수 없습니다: {path} ({error})") from None
    if set(raw) != {"version", *_QUESTION_KINDS}:
        raise InvalidPrompt(f"프롬프트 파일에는 version과 {list(_QUESTION_KINDS)}만 있어야 합니다: {sorted(raw)}")
    if raw["version"] != expected_version:
        raise InvalidPrompt(f"프롬프트 파일 안의 판({raw['version']!r})이 설정의 판({expected_version})과 다릅니다: {path}")
    texts = []
    for kind in _QUESTION_KINDS:
        table = raw[kind]
        if not isinstance(table, dict) or set(table) != {"system", "user"} \
                or not all(isinstance(text, str) and text.strip() for text in table.values()):
            raise InvalidPrompt(f"{kind}에는 비어 있지 않은 system과 user가 있어야 합니다")
        texts.append(QuestionText(table["system"].strip(), table["user"].strip()))
    return TagPrompt(raw["version"], *texts)


def describe_choices(choices: Sequence[Choice]) -> str:
    """물음에 끼워 넣는 태그 목록. 한 줄에 태그 하나: '- 이름: 설명'."""
    return "\n".join(f"- {choice.name}: {choice.description}" for choice in choices)


def answers_shape(names: Sequence[str]) -> dict:
    """모두 고르기에서 모델이 지켜야 하는 답의 모양(JSON 틀): 태그 이름을 0개 이상 담는다."""
    return {
        "type": "object",
        "properties": {ANSWERS_FIELD: {"type": "array", "items": {"type": "string", "enum": list(names)}}},
        "required": [ANSWERS_FIELD],
    }


def read_answers(answer: str, names: Sequence[str]) -> tuple[str, ...] | None:
    """모두 고르기의 답에서 고른 태그 이름들을 읽는다. 읽을 수 없거나 주지 않은 이름이 있으면 None."""
    try:
        data = json.loads(answer)
    except ValueError:
        return None
    picked = data.get(ANSWERS_FIELD) if isinstance(data, dict) else None
    if not isinstance(picked, list) or not all(isinstance(name, str) and name in names for name in picked):
        return None
    return tuple(name for name in names if name in picked)      # 주어진 순서로, 겹친 것은 한 번만


@dataclass(slots=True)
class Asking:
    """제목 하나를 두고 묻는 일. 몇 번 물었는지와 답을 몇 번 읽지 못했는지를 센다."""
    client: LlmClient
    prompt: TagPrompt
    title: str
    questions: int = 0
    unread_answers: int = 0

    def pick_one(self, choices: Sequence[Choice]) -> str | None:
        """태그 가운데 하나를 고르게 한다. 어느 것도 맞지 않는다고 했거나 답을 읽지 못했으면 None."""
        names = (*(choice.name for choice in choices), NONE_CHOICE)
        user = (self.prompt.pick_one.user.replace(CHOICES_SLOT, describe_choices(choices))
                .replace(NONE_SLOT, NONE_CHOICE))
        picked = read_choice(self._answer(self.prompt.pick_one.system, user, answer_shape(names)), names)
        if picked == UNREADABLE:
            self.unread_answers += 1
        return None if picked in (UNREADABLE, NONE_CHOICE) else picked

    def pick_many(self, choices: Sequence[Choice]) -> tuple[str, ...]:
        """태그 가운데 맞는 것을 모두 고르게 한다. 답을 읽지 못했으면 하나도 고르지 않은 것으로 본다."""
        names = tuple(choice.name for choice in choices)
        user = self.prompt.pick_many.user.replace(CHOICES_SLOT, describe_choices(choices))
        picked = read_answers(self._answer(self.prompt.pick_many.system, user, answers_shape(names)), names)
        if picked is None:
            self.unread_answers += 1
        return picked or ()

    def confirms(self, choice: Choice) -> bool:
        """제목이 그 태그의 기사인지 예/아니오로 묻는다. 답을 읽지 못했으면 아니라고 본다."""
        text = self.prompt.yes_no
        system = text.system.replace(YES_SLOT, YES).replace(NO_SLOT, NO)
        user = text.user.replace(TAG_SLOT, choice.name).replace(DESCRIPTION_SLOT, choice.description)
        picked = read_choice(self._answer(system, user, answer_shape((YES, NO))), (YES, NO))
        if picked == UNREADABLE:
            self.unread_answers += 1
        return picked == YES

    def _answer(self, system: str, user: str, shape: dict) -> str:
        self.questions += 1
        return self.client.answer(system, user.replace(TITLE_SLOT, self.title), shape)


# ── 붙이는 방식 여섯 ────────────────────────────────────────────────────────────

def pick_one_of_all_details(tag_set: TagSet, asking: Asking) -> frozenset[Tag]:
    """방식 A: 모든 세부 태그 가운데 하나를 한 번에 고른다."""
    tag_by_detail = {tag.detail: tag for tag in tag_set.all_tags}
    picked = asking.pick_one([tag_set.definition_of(tag) for tag in tag_set.all_tags])
    return frozenset({tag_by_detail[picked]}) if picked is not None else frozenset()


def pick_one_upper_then_one_detail(tag_set: TagSet, asking: Asking) -> frozenset[Tag]:
    """방식 B: 상위 태그 하나를 고르고, 그 아래에서 세부 태그 하나를 고른다."""
    upper = asking.pick_one(tag_set.uppers)
    if upper is None:
        return frozenset()
    detail = asking.pick_one(tag_set.upper(upper).details)
    return frozenset({Tag(upper, detail if detail is not None else UPPER_ONLY)})


def pick_many_uppers_then_many_details(tag_set: TagSet, asking: Asking) -> frozenset[Tag]:
    """방식 C: 상위 태그를 모두 고르고, 고른 상위 태그마다 세부 태그를 모두 고른다."""
    tags: set[Tag] = set()
    for upper in asking.pick_many(tag_set.uppers):
        details = asking.pick_many(tag_set.upper(upper).details)
        tags |= {Tag(upper, detail) for detail in details} or {Tag(upper)}
    return frozenset(tags)


def confirm_tags_named_by_words(tag_set: TagSet, asking: Asking) -> frozenset[Tag]:
    """방식 D: 제목에 든 낱말로 후보 태그를 뽑고, 후보마다 예/아니오로 확인한다. 후보가 없으면 묻지 않는다."""
    candidates = sorted(tag_set.tags_named_in(asking.title))
    return frozenset(tag for tag in candidates if asking.confirms(tag_set.definition_of(tag)))


def name_tags_by_words(tag_set: TagSet, asking: Asking) -> frozenset[Tag]:
    """방식 E: 제목에 든 낱말이 가리키는 태그를 그대로 붙인다. LLM에 묻지 않는다."""
    return tag_set.tags_named_in(asking.title)


def pick_one_and_confirm_named(tag_set: TagSet, asking: Asking) -> frozenset[Tag]:
    """방식 F: 방식 B와 방식 D를 둘 다 하고, 어느 한쪽이라도 붙인 태그를 모두 붙인다.

    B는 낱말이 없어도 회사와 일로 산업을 알아내고, D는 한 제목의 둘째 산업을 찾는다. 서로 놓치는 곳이 달라서 합친다.
    """
    picked = pick_one_upper_then_one_detail(tag_set, asking)
    return merged_tags(picked, confirm_tags_named_by_words(tag_set, asking))


Method = Callable[[TagSet, Asking], frozenset[Tag]]
METHODS: dict[str, Method] = {
    "A": pick_one_of_all_details,
    "B": pick_one_upper_then_one_detail,
    "C": pick_many_uppers_then_many_details,
    "D": confirm_tags_named_by_words,
    "E": name_tags_by_words,
    "F": pick_one_and_confirm_named,
}
assert tuple(METHODS) == TAG_METHODS
METHOD_NAMES = {
    "A": "세부 태그 하나를 한 번에",
    "B": "상위 하나, 세부 하나",
    "C": "상위 여럿, 세부 여럿",
    "D": "낱말로 후보, 하나씩 확인",
    "E": "낱말로만, 묻지 않음",
    "F": "B와 D를 합침",
}
METHODS_READING_WORDS = frozenset({"D", "E", "F"})   # 낱말을 고치면 붙는 태그가 달라지는 방식
METHODS_NOT_ASKING = frozenset({"E"})           # LLM에 묻지 않는 방식. Ollama가 꺼져 있어도 된다
WORDS_TAGGER = "words"                          # LLM에 묻지 않는 방식에서, 이름의 모델 자리에 적는 말


def asks_model(method: str) -> bool:
    """이 방식이 LLM에 묻는가."""
    return method not in METHODS_NOT_ASKING


@dataclass(frozen=True, slots=True)
class TagResult:
    """제목 하나에 태그를 붙인 결과."""
    tags: frozenset[Tag]
    questions: int        # 이 제목을 두고 모델에 물은 횟수
    unread_answers: int   # 그 가운데 답을 읽지 못한 횟수


def tagger_name(model: str, prompt_version: int, method: str, tag_set: TagSet) -> str:
    """태그를 붙인 쪽의 이름. 붙는 태그를 바꿀 수 있는 것이 하나라도 바뀌면 이름도 바뀐다.

    - LLM에 묻는 방식: 모델, 프롬프트 판, 방식, 태그 묶음.  예: llm:qwen3-8b:p1:tag-c:4cfe5b8bef88
    - 낱말을 보는 방식은 끝에 낱말의 지문이 더 붙는다.       예: llm:qwen3-8b:p1:tag-d:4cfe5b8bef88:0a1b2c3d4e5f
    - LLM에 묻지 않는 방식은 모델과 프롬프트 판을 적지 않는다. 예: words:tag-e:4cfe5b8bef88:0a1b2c3d4e5f
    """
    who = labeler_name(model, prompt_version) if asks_model(method) else WORDS_TAGGER
    name = f"{who}:tag-{method.lower()}:{tag_set.fingerprint}"
    return f"{name}:{tag_set.words_fingerprint}" if method in METHODS_READING_WORDS else name


class NewsTagger:
    """제목 하나를 받아 정한 방식으로 태그를 붙인다."""

    def __init__(self, client: LlmClient, prompt: TagPrompt, tag_set: TagSet, method: str):
        if method not in METHODS:
            raise ValueError(f"없는 방식입니다: {method!r} (있는 것: {sorted(METHODS)})")
        self.client = client
        self.prompt = prompt
        self.tag_set = tag_set
        self.method = method
        self.asks_model = asks_model(method)
        self.name = tagger_name(client.model, prompt.version, method, tag_set)

    def tag(self, title: str) -> TagResult:
        asking = Asking(self.client, self.prompt, title)
        tags = METHODS[self.method](self.tag_set, asking)
        return TagResult(tags, asking.questions, asking.unread_answers)
