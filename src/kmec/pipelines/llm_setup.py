"""LLM에 묻는 명령들이 함께 쓰는 준비: Ollama에 묻는 것 만들기, 모델이 있는지 보기, 닿지 않을 때 다시 묻기.

Ollama: 모델을 그래픽카드에 올려 두고 물음에 답하는 프로그램. 이 컴퓨터 안에서 돈다.
명령 하나(label_llm)에 들어 있던 것을 여러 명령이 가져다 써서 따로 두었다 (docs/design.md 32번).
"""
from collections.abc import Callable

from kmec.domain.categories import CategorySet
from kmec.domain.settings import LlmSettings, Settings
from kmec.label.llm import LabelPrompt, LlmClient, LlmLabeler, load_prompt
from kmec.label.ollama_client import FixedStartClient, LlmRequestRejected, LlmUnavailable, OllamaClient


class ModelNotOnServer(RuntimeError):
    """설정에 적힌 모델이 Ollama에 없다."""


class LlmStopped(RuntimeError):
    """Ollama에서 답을 받지 못해 중간에 멈췄다. 그때까지 붙인 라벨은 저장되어 있다."""


# LLM 쪽 문제로 멈춘 것으로 보는 오류들. 오류로 올리지 않고 '멈춤'으로 알린다
STOPS = (LlmStopped, LlmUnavailable, LlmRequestRejected, ModelNotOnServer)


def answer_token_limit(llm: LlmSettings, prompt: LabelPrompt) -> int:
    """이 프롬프트로 물을 때 답의 최대 길이(토큰). 근거와 이유도 받는 프롬프트는 답이 길어서 더 받는다."""
    return llm.explained_max_output_tokens if prompt.explains else llm.max_output_tokens


def make_llm_client(llm: LlmSettings, max_output_tokens: int | None = None) -> FixedStartClient:
    """설정대로 Ollama에 묻는 것을 만든다. 아직 Ollama에 묻지는 않는다.

    실행 한 번에 하나씩 만든다. 처음 물을 때 모델을 내렸다 올리고 맨 처음 물음을 보내기 때문이다.
    답의 최대 길이를 따로 주지 않으면 설정의 max_output_tokens 를 쓴다.
    """
    server = OllamaClient(llm.base_url, llm.model, num_ctx=llm.num_ctx,
                          max_output_tokens=llm.max_output_tokens if max_output_tokens is None
                          else max_output_tokens,
                          timeout_seconds=llm.timeout_seconds,
                          keep_alive_seconds=llm.keep_alive_seconds)
    return FixedStartClient(server, llm.first_question)


def make_llm_labeler(settings: Settings, categories: CategorySet) -> LlmLabeler:
    """설정대로 LLM 라벨러를 만든다. 아직 Ollama에 묻지는 않는다."""
    llm = settings.llm
    prompt = load_prompt(settings.prompt_file, llm.prompt_version)
    return LlmLabeler(make_llm_client(llm, answer_token_limit(llm, prompt)), prompt, categories)


def require_model(client: LlmClient) -> str:
    """모델이 Ollama에 있는지 보고 그 모델의 지문을 돌려준다. 없으면 ModelNotOnServer."""
    digest = client.model_digest()
    if digest is None:
        raise ModelNotOnServer(f"Ollama에 모델이 없습니다: {client.model}")
    return digest


def ask_until_answered[Answer](ask: Callable[[], Answer], llm: LlmSettings,
                               sleep: Callable[[float], None]) -> Answer:
    """한 건을 묻는다(ask). Ollama에 닿지 못하면 기다렸다가 다시 묻고, 정한 횟수를 넘기면 멈춘다."""
    reason = ""
    for attempt in range(1, llm.attempts + 1):
        try:
            return ask()
        except LlmUnavailable as error:
            reason = str(error)
        if attempt < llm.attempts:
            sleep(llm.retry_wait_seconds)
    raise LlmStopped(f"{llm.attempts}번 물었지만 답을 받지 못했습니다 ({reason}). "
                     "다시 실행하면 남은 것부터 이어서 합니다.")
