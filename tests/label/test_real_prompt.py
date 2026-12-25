"""저장소에 실제로 들어 있는 프롬프트 파일(configs/prompts/)을 본다."""
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.settings import load_settings
from kmec.label.llm import ANSWER_FIELD, EVIDENCE_FIELD, REASON_FIELD, load_prompt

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


# ── 2판: 근거와 이유도 받는 프롬프트 ───────────────────────────────────────────
# 설정이 아직 1판을 가리키더라도 2판 파일은 읽혀야 한다. 2판을 쓸지는 견주어 본 뒤에 정한다.

P2_FILE = CONFIGS / "prompts" / "label_p2.toml"


def test_the_second_prompt_loads_and_asks_for_evidence_and_reason():
    prompt = load_prompt(P2_FILE, 2)
    assert (prompt.version, prompt.explains) == (2, True)


def test_the_first_prompt_still_asks_for_the_category_only():
    assert load_prompt(CONFIGS / "prompts" / "label_p1.toml", 1).explains is False


def test_the_filled_second_prompt_names_every_real_category_and_the_three_answer_fields():
    categories = load_categories(load_settings(CONFIGS).categories_file)
    system = load_prompt(P2_FILE, 2).system_text(categories)
    for category in categories.categories:
        assert f"- {category.key}: {category.name} ({category.description})" in system
    for field in (ANSWER_FIELD, EVIDENCE_FIELD, REASON_FIELD):
        assert f"- {field}:" in system
    assert "{" not in system and "}" not in system


def test_the_second_prompt_chooses_the_category_by_the_same_instructions_as_the_first():
    """범주를 고르는 지시가 같아야, 1판과 2판의 차이를 "근거와 이유를 받는가" 하나로 볼 수 있다."""
    first, second = load_prompt(CONFIGS / "prompts" / "label_p1.toml", 1), load_prompt(P2_FILE, 2)
    for line in ("- 제목에 적힌 내용만 보고 고릅니다. 제목에 없는 내용을 짐작해 보태지 않습니다.",
                 "- 어느 범주에도 들지 않으면 {fallback} 를 고릅니다.",
                 '각 줄은 "범주 키: 이름 (설명)" 입니다.'):
        assert line in first.system and line in second.system
    assert first.user == second.user
    assert "설명을 덧붙이지 않습니다" in first.system and "설명을 덧붙이지 않습니다" not in second.system


def test_the_second_prompt_tells_the_model_not_to_judge_good_or_bad():
    system = load_prompt(P2_FILE, 2).system
    assert "좋은 소식인지 나쁜 소식인지" in system and "적지 않습니다" in system
    assert "제목에서 글자 그대로 옮깁니다" in system
