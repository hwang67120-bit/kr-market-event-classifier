"""진짜 Ollama에 묻는 시험의 준비물.

이 폴더의 시험은 가짜 Ollama를 쓰지 않는다. 이 컴퓨터의 설정(configs/base.toml, 있으면 local.toml)에 적힌
Ollama와 모델에 정말로 묻는다. Ollama가 꺼져 있거나 모델이 없으면 시험을 건너뛴다(실패가 아니다).
자료는 시험마다 새로 만드는 임시 저장소에만 쌓인다. 실제 자료와 견본 자료는 열지 않는다.
"""
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from kmec.domain.settings import Settings, load_settings
from kmec.label.ollama_client import LlmUnavailable, OllamaClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SECONDS_TO_FIND_THE_SERVER = 3      # Ollama가 켜져 있는지 볼 때만 쓰는 짧은 시간 제한


def skip_unless_model_is_served(settings: Settings, model: str) -> None:
    """그 모델에 물을 수 있는지 본다. Ollama가 꺼져 있거나 모델이 없으면 시험을 건너뛴다."""
    llm = settings.llm
    server = OllamaClient(llm.base_url, model, num_ctx=llm.num_ctx, max_output_tokens=llm.max_output_tokens,
                          timeout_seconds=SECONDS_TO_FIND_THE_SERVER, keep_alive_seconds=llm.keep_alive_seconds)
    try:
        digest = server.model_digest()
    except LlmUnavailable:
        pytest.skip(f"Ollama가 꺼져 있어 건너뜁니다: {llm.base_url}")
    if digest is None:
        pytest.skip(f"Ollama에 모델이 없어 건너뜁니다: {model}")


@pytest.fixture(scope="session")
def served_settings() -> Settings:
    """이 컴퓨터의 설정. 설정에 적힌 모델에 물을 수 없으면 이것을 쓰는 시험을 모두 건너뛴다."""
    settings = load_settings(REPO_ROOT / "configs")
    skip_unless_model_is_served(settings, settings.llm.model)
    return settings


@pytest.fixture
def repo(served_settings, tmp_path, monkeypatch) -> Path:
    """설정 파일을 복사해 만든 임시 저장소. 이 컴퓨터의 LLM 주소(local.toml)도 함께 가져온다."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "repo" / "configs")
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.delenv("KMEC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DART_API_KEY", raising=False)
    return tmp_path / "repo"


@pytest.fixture
def settings(repo) -> Settings:
    return load_settings(repo / "configs")


@pytest.fixture
def second_prompt_settings(settings) -> Settings:
    """근거와 이유도 받는 프롬프트 2판을 쓰는 설정."""
    return replace(settings, llm=replace(settings.llm, prompt_version=2))
