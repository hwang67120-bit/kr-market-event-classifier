"""저장소에 실제로 들어 있는 프롬프트 파일(configs/prompts/)을 본다."""
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.settings import load_settings
from kmec.label.llm import load_prompt

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_the_prompt_named_in_the_settings_loads():
    settings = load_settings(CONFIGS)
    prompt = load_prompt(settings.prompt_file, settings.llm.prompt_version)
    assert prompt.version == settings.llm.prompt_version


def test_the_filled_prompt_names_every_real_category_and_leaves_no_empty_slot():
    settings = load_settings(CONFIGS)
    categories = load_categories(settings.categories_file)
    system = load_prompt(settings.prompt_file, settings.llm.prompt_version).system_text(categories)
    for category in categories.categories:
        assert f"- {category.key}: {category.name} ({category.description})" in system
    assert f"{categories.fallback} 를 고릅니다" in system
    assert "{" not in system and "}" not in system
