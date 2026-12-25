"""Ollama에 묻는 곳 (docs/design.md 8번, 18번).

같은 제목에는 같은 답이 나오게 한다:
- 온도 0, 시드 고정.
- 문맥 길이와 답의 최대 길이를 물을 때마다 직접 적는다. Ollama 기본값에 기대지 않는다.
- 답의 모양(JSON 틀)을 함께 보낸다. Ollama는 그 모양으로만 답한다.
- 답하기 전에 생각을 적지 않게 한다. 생각을 적는 모델은 짧은 답 길이를 생각에 다 써서 답이 비어 온다
  (docs/troubleshooting.md 4번).
- 실행마다 모델을 내렸다가, 늘 같은 물음을 맨 처음에 보낸다 (FixedStartClient, docs/troubleshooting.md 1번).

글을 벡터(숫자 줄)로 바꾸는 일도 같은 Ollama에 묻는다 (OllamaEmbedder).
"""
import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

USER_AGENT = "kmec-labeler"
FIXED_SEED = 0
THINKS_BEFORE_ANSWERING = False   # 모델이 답하기 전에 생각을 적는가. 생각을 적지 않는 모델에는 보내도 달라지는 것이 없다
_MAX_REASON_CHARS = 200


class LlmUnavailable(RuntimeError):
    """Ollama에 닿지 못했거나 Ollama가 탈이 났다. 잠시 뒤 다시 물어볼 만하다."""


class LlmRequestRejected(RuntimeError):
    """Ollama가 물음을 거절했다 (예: 없는 모델). 다시 물어도 같다."""


def _server_reason(error: urllib.error.HTTPError) -> str:
    """Ollama가 오류와 함께 보낸 설명. 읽을 수 없으면 빈 글."""
    try:
        reason = json.loads(error.read().decode("utf-8")).get("error", "")
    except (ValueError, AttributeError, OSError):
        return ""
    return str(reason)[:_MAX_REASON_CHARS]


def call_json(url: str, body: dict | None, timeout: float) -> dict:
    """body가 있으면 POST로 보내고 없으면 GET으로 부른다. Ollama가 보낸 JSON 묶음을 돌려준다."""
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json", "Accept": "application/json", "User-Agent": USER_AGENT,
    })
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        problem = f"응답 코드 {error.code}: {_server_reason(error)}"
        if 400 <= error.code < 500:
            raise LlmRequestRejected(f"Ollama가 물음을 거절했습니다 ({problem})") from None
        raise LlmUnavailable(f"Ollama가 오류로 답했습니다 ({problem})") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
        raise LlmUnavailable(f"Ollama에 닿지 못했습니다 ({type(error).__name__})") from None
    try:
        reply = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise LlmUnavailable(f"Ollama의 답이 JSON이 아닙니다 (길이 {len(raw)})") from None
    if not isinstance(reply, dict):
        raise LlmUnavailable("Ollama의 답이 이름과 값의 묶음이 아닙니다")
    return reply


@dataclass(frozen=True, slots=True)
class OllamaClient:
    base_url: str
    model: str
    num_ctx: int
    max_output_tokens: int
    timeout_seconds: float
    keep_alive_seconds: int
    send: Callable[[str, dict | None, float], dict] = call_json

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        """지시문(system)과 물음(user)을 보내고, 모델이 쓴 답의 원문을 돌려준다."""
        reply = self.send(f"{self.base_url}/api/chat", self._chat_body(system, user, answer_shape),
                          self.timeout_seconds)
        message = reply.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LlmUnavailable("Ollama의 답에 글이 없습니다")
        return content

    def model_digest(self) -> str | None:
        """Ollama에 있는 이 모델의 지문. 이름이 같아도 모델을 새로 받아 내용이 바뀌면 지문이 달라진다.

        Ollama에 이 모델이 없으면 None.
        """
        reply = self.send(f"{self.base_url}/api/tags", None, self.timeout_seconds)
        models = reply.get("models")
        for model in models if isinstance(models, list) else []:
            if isinstance(model, dict) and model.get("name") == self.model:
                return model.get("digest")
        return None

    def unload(self) -> None:
        """모델을 GPU 메모리에서 내린다. 다음 물음이 오면 Ollama가 새로 올린다. 올라가 있지 않아도 탈이 없다."""
        self.send(f"{self.base_url}/api/generate", {"model": self.model, "keep_alive": 0},
                  self.timeout_seconds)

    def _chat_body(self, system: str, user: str, answer_shape: dict) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,              # 답을 조각조각 받지 않고 한 번에 받는다
            "format": answer_shape,
            "think": THINKS_BEFORE_ANSWERING,
            "options": {"temperature": 0, "seed": FIXED_SEED, "num_ctx": self.num_ctx,
                        "num_predict": self.max_output_tokens},
            "keep_alive": self.keep_alive_seconds,
        }


@dataclass(slots=True)
class FixedStartClient:
    """실행마다 같은 상태에서 묻게 하는 것. 실행 한 번에 하나씩 새로 만들어 쓴다.

    Ollama는 모델을 올린 뒤 맨 처음 받은 물음에 따라 그 뒤의 답이 달라진다 (docs/troubleshooting.md 1번).
    그래서 처음 물을 때 모델을 내렸다가, 늘 같은 물음(first_question)을 먼저 보낸다.
    지시문이 바뀌면 그 지시문으로도 같은 물음을 한 번 먼저 보낸다.
    """
    client: OllamaClient
    first_question: str
    _started_systems: set[str] = field(default_factory=set)   # 맨 처음 물음을 이미 보낸 지시문

    @property
    def model(self) -> str:
        return self.client.model

    def answer(self, system: str, user: str, answer_shape: dict) -> str:
        if system not in self._started_systems:
            self._start(system, answer_shape)
        return self.client.answer(system, user, answer_shape)

    def model_digest(self) -> str | None:
        return self.client.model_digest()

    def _start(self, system: str, answer_shape: dict) -> None:
        """이 지시문으로 맨 처음 물음을 보낸다. 이번 실행의 첫 물음이면 모델부터 내린다. 답은 쓰지 않는다."""
        if not self._started_systems:
            self.client.unload()
        self.client.answer(system, self.first_question, answer_shape)
        self._started_systems.add(system)


def _is_vector(value: object) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value))


@dataclass(frozen=True, slots=True)
class OllamaEmbedder:
    """임베딩 모델(글을 벡터로 바꾸는 모델)에 묻는 곳."""
    base_url: str
    model: str
    timeout_seconds: float
    keep_alive_seconds: int
    send: Callable[[str, dict | None, float], dict] = call_json

    def vectors(self, texts: Sequence[str]) -> list[list[float]]:
        """글마다 벡터 하나를, 받은 순서대로 돌려준다."""
        body = {"model": self.model, "input": list(texts), "keep_alive": self.keep_alive_seconds}
        vectors = self.send(f"{self.base_url}/api/embed", body, self.timeout_seconds).get("embeddings")
        if (not isinstance(vectors, list) or len(vectors) != len(texts)
                or not all(_is_vector(vector) for vector in vectors)):
            raise LlmUnavailable(f"Ollama의 답에 벡터 {len(texts)}개가 들어 있지 않습니다")
        return vectors
