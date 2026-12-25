"""LLM 라벨: 제목 하나를 LLM에 물어 범주를 붙인다 (docs/design.md 8번).

- 프롬프트(모델에게 주는 지시문)는 configs/prompts/ 에 판 번호를 붙여 둔다.
- 범주 목록은 프롬프트에 직접 적지 않는다. 범주 설정에서 읽어 {categories} 자리에 끼워 넣는다.
- 모델의 답을 읽을 수 없거나 답이 범주 목록에 없으면, 버리지 않고 parse_fail 라벨로 남긴다.
- 프롬프트에는 두 가지가 있다. 범주만 받는 것(1판)과, 근거와 이유도 받는 것(2판부터, 파일에 explains = true).
  어느 쪽이든 라벨에는 범주와 답 원문을 남긴다. 답 원문에서 근거와 이유를 읽어 보여 주는 일은
  kmec.label.llm_evidence 가 한다.
"""
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kmec.domain.categories import PARSE_FAIL, CategorySet
from kmec.domain.document import Document
from kmec.domain.label import Label

# 프롬프트에서 채워지는 자리
CATEGORIES_SLOT = "{categories}"
FALLBACK_SLOT = "{fallback}"
TITLE_SLOT = "{title}"

ANSWER_FIELD = "category"     # 모델의 답(JSON)에서 범주 키가 담기는 이름
EVIDENCE_FIELD = "evidence"   # 근거: 그 범주를 고르게 한 말. 제목에서 옮긴 것이어야 한다
REASON_FIELD = "reason"       # 이유: 왜 그 범주인지 한 문장
MAX_EVIDENCE_CHARS = 300      # 근거로 남기는 답 원문의 최대 길이 (범주만 받는 프롬프트)
MAX_EXPLAINED_ANSWER_CHARS = 1000   # 근거와 이유도 받는 프롬프트의 답 원문은 길어서 더 남긴다

LLM_LABELER_PREFIX = "llm:"   # LLM이 붙인 라벨의 라벨러 이름은 이렇게 시작한다
_PROMPT_KEYS = frozenset({"version", "system", "user"})
_EXPLAINS_KEY = "explains"    # 프롬프트 파일에서 "근거와 이유도 받는다"를 적는 이름

_NOT_FOR_LABELER_NAME = re.compile(r"[^a-z0-9_.\-]+")


class InvalidPrompt(ValueError):
    """프롬프트 파일이 맞지 않는다."""


def prompt_fingerprint(system: str, user: str) -> str:
    """프롬프트 내용의 지문. 판 번호를 올리지 않고 내용을 고치면 이 값이 달라진다."""
    return hashlib.sha256(f"{system}\n---\n{user}".encode("utf-8")).hexdigest()[:12]


def describe_categories(categories: CategorySet) -> str:
    """프롬프트에 끼워 넣는 범주 목록. 한 줄에 범주 하나: '- 키: 이름 (설명)'."""
    return "\n".join(f"- {c.key}: {c.name} ({c.description})" for c in categories.categories)


@dataclass(frozen=True, slots=True)
class LabelPrompt:
    version: int
    system: str   # 지시문. 범주 목록이 들어갈 자리가 있다
    user: str     # 물음. 제목이 들어갈 자리가 있다
    explains: bool = False   # 범주와 함께 근거와 이유도 받는가

    def __post_init__(self) -> None:
        if not isinstance(self.explains, bool):
            raise InvalidPrompt(f"explains는 true 나 false 여야 합니다: {self.explains!r}")
        if not isinstance(self.version, int) or isinstance(self.version, bool) or self.version < 1:
            raise InvalidPrompt(f"version은 1 이상의 정수여야 합니다: {self.version!r}")
        for name in ("system", "user"):
            text = getattr(self, name)
            if not isinstance(text, str) or not text.strip():
                raise InvalidPrompt(f"{name}이 비어 있습니다")
        if self.system.count(CATEGORIES_SLOT) != 1:
            raise InvalidPrompt(f"system에는 {CATEGORIES_SLOT} 자리가 한 번 있어야 합니다")
        if self.user.count(TITLE_SLOT) != 1 or TITLE_SLOT in self.system:
            raise InvalidPrompt(f"{TITLE_SLOT} 자리는 user에만 한 번 있어야 합니다")

    @property
    def fingerprint(self) -> str:
        """프롬프트 내용의 지문. 근거와 이유도 받는 프롬프트는 글이 같아도 지문이 다르다."""
        asked_for = f"\n---\n{_EXPLAINS_KEY}" if self.explains else ""
        return prompt_fingerprint(self.system, self.user + asked_for)

    def system_text(self, categories: CategorySet) -> str:
        return (self.system.replace(CATEGORIES_SLOT, describe_categories(categories))
                .replace(FALLBACK_SLOT, categories.fallback))

    def user_text(self, title: str) -> str:
        return self.user.replace(TITLE_SLOT, title)


def _read_prompt_entries(path: Path, expected_version: int, also_allowed: frozenset[str]) -> dict:
    """프롬프트 파일의 항목을 읽는다. 파일 안의 판이 기대한 판(파일 이름의 판)과 다르면 오류."""
    try:
        with open(path, "rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError:
        raise InvalidPrompt(f"프롬프트 파일이 없습니다: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise InvalidPrompt(f"프롬프트 파일을 읽을 수 없습니다: {path} ({error})") from None
    if not _PROMPT_KEYS <= set(raw) <= _PROMPT_KEYS | also_allowed:
        raise InvalidPrompt(
            f"프롬프트 파일에는 {sorted(_PROMPT_KEYS | also_allowed)}만 있어야 하고, "
            f"{sorted(_PROMPT_KEYS)}는 꼭 있어야 합니다: {sorted(raw)}"
        )
    if raw["version"] != expected_version:
        raise InvalidPrompt(
            f"프롬프트 파일 안의 판({raw['version']!r})이 설정의 판({expected_version})과 다릅니다: {path}"
        )
    if not isinstance(raw["system"], str) or not isinstance(raw["user"], str):
        raise InvalidPrompt("system과 user는 글자여야 합니다")
    return raw


def read_prompt_file(path: Path, expected_version: int) -> tuple[int, str, str]:
    """프롬프트 파일에서 (판, system, user)를 읽는다. 그 셋 말고 다른 항목이 있으면 오류."""
    raw = _read_prompt_entries(path, expected_version, also_allowed=frozenset())
    return raw["version"], raw["system"].strip(), raw["user"].strip()


def load_prompt(path: Path, expected_version: int) -> LabelPrompt:
    """라벨 프롬프트 파일을 읽는다. 라벨 프롬프트에는 explains 를 더 적을 수 있다."""
    raw = _read_prompt_entries(path, expected_version, also_allowed=frozenset({_EXPLAINS_KEY}))
    return LabelPrompt(raw["version"], raw["system"].strip(), raw["user"].strip(),
                       explains=raw.get(_EXPLAINS_KEY, False))


def answer_shape(categories: CategorySet) -> dict:
    """모델이 지켜야 하는 답의 모양(JSON 틀): 범주 키 가운데 하나만 담는다."""
    return {
        "type": "object",
        "properties": {ANSWER_FIELD: {"type": "string", "enum": list(categories.keys)}},
        "required": [ANSWER_FIELD],
    }


def explained_answer_shape(categories: CategorySet) -> dict:
    """근거와 이유도 받는 프롬프트의 답 모양: 범주 키, 근거, 이유. 범주를 먼저 적게 한다."""
    return {
        "type": "object",
        "properties": {
            ANSWER_FIELD: {"type": "string", "enum": list(categories.keys)},
            EVIDENCE_FIELD: {"type": "string"},
            REASON_FIELD: {"type": "string"},
        },
        "required": [ANSWER_FIELD, EVIDENCE_FIELD, REASON_FIELD],
    }


def read_answer(answer: str, categories: CategorySet) -> str:
    """모델의 답에서 범주 키를 읽는다. 읽을 수 없거나 목록에 없는 키면 PARSE_FAIL."""
    try:
        data = json.loads(answer)
    except ValueError:
        return PARSE_FAIL
    key = data.get(ANSWER_FIELD) if isinstance(data, dict) else None
    return key if isinstance(key, str) and key in categories else PARSE_FAIL


def labeler_name(model: str, prompt_version: int) -> str:
    """LLM 라벨러의 이름. 모델이나 프롬프트 판이 바뀌면 이름도 바뀐다. 예: llm:qwen2.5-latest:p1"""
    return f"{LLM_LABELER_PREFIX}{_NOT_FOR_LABELER_NAME.sub('-', model.lower())}:p{prompt_version}"


class LlmClient(Protocol):
    """Ollama에 묻는 것. 실제로는 OllamaClient이고, 시험에서는 가짜로 바꾼다."""
    model: str

    def answer(self, system: str, user: str, answer_shape: dict) -> str: ...

    def model_digest(self) -> str | None: ...


class LlmLabeler:
    """문서 한 건을 받아 LLM 라벨 한 건을 돌려준다."""

    def __init__(self, client: LlmClient, prompt: LabelPrompt, categories: CategorySet):
        self.client = client
        self.prompt = prompt
        self.categories = categories
        self.labeler = labeler_name(client.model, prompt.version)
        # 지시문과 답의 모양은 모든 제목에 같으므로 한 번만 만든다.
        self._system = prompt.system_text(categories)
        self._answer_shape = explained_answer_shape(categories) if prompt.explains else answer_shape(categories)
        self._kept_answer_chars = MAX_EXPLAINED_ANSWER_CHARS if prompt.explains else MAX_EVIDENCE_CHARS

    def label(self, document: Document) -> Label:
        return self.label_title(document.doc_id, document.title)

    def label_title(self, doc_id: str, title: str) -> Label:
        """제목 하나를 물어 라벨을 만든다. 저장된 문서가 아닌 제목도 물을 수 있게 문서 번호를 따로 받는다."""
        answer = self.client.answer(self._system, self.prompt.user_text(title), self._answer_shape)
        return Label(doc_id, self.labeler, read_answer(answer, self.categories),
                     self.categories.version, evidence=answer[:self._kept_answer_chars])
