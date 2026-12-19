"""저장소에 실제로 들어 있는 테마 프롬프트 파일(configs/prompts/theme_*)을 본다.

docs/design.md 18번의 숫자는 아래에 적은 지시문으로 잰 것이다.
프롬프트 파일이나 테마 함정의 칸을 고치면 이 시험이 실패해, 숫자를 낸 조건이 바뀐 것을 알려 준다.
"""
from pathlib import Path

from kmec.domain.settings import load_settings
from kmec.domain.theme_traps import load_theme_traps
from kmec.label.theme_llm import NO, YES, bucket_question, load_theme_prompt, yes_no_question

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

MEASURED_BUCKET_SYSTEM = """\
너는 뉴스 제목을 주식 테마 칸에 넣는 일을 한다.
제목 하나를 받으면 아래 칸 가운데 가장 맞는 칸 하나를 고른다.
- 태양광: 태양광 발전. 태양전지 셀, 모듈, 패널, 폴리실리콘, 인버터
- 풍력: 풍력 발전. 해상풍력, 터빈, 블레이드, 타워, 하부구조물
- 수력: 수력 발전. 댐, 양수발전, 소수력, 수차
- 태양열: 태양열 이용. 집열기, 온수, 난방
- 천연에너지 일반: 신재생에너지 전반. 재생에너지 정책, RE100, 탄소중립, 친환경 에너지
- 다른 에너지: 원자력, 수소, LNG 화력, 에너지저장장치
- 관계없음: 위의 어느 칸에도 맞지 않는 제목
JSON으로만 답한다."""

# 2판: docs/design.md 20번의 숫자를 낸 지시문
MEASURED_BUCKET_SYSTEM_2 = """\
너는 뉴스 제목을 주식 테마 칸에 넣는 일을 한다.
칸마다 이름과 설명이 있다. 제목이 어떤 칸의 설명에 적힌 것을 직접 다룰 때만 그 칸을 고른다.
- 태양광: 태양광 발전. 태양전지 셀, 모듈, 패널, 폴리실리콘, 인버터
- 풍력: 풍력 발전. 해상풍력, 터빈, 블레이드, 타워, 하부구조물
- 수력: 수력 발전. 댐, 양수발전, 소수력, 수차
- 태양열: 태양열 이용. 집열기, 온수, 난방
- 천연에너지 일반: 신재생에너지 전반. 재생에너지 정책, RE100, 탄소중립, 친환경 에너지
- 다른 에너지: 원자력, 수소, LNG 화력, 에너지저장장치
- 관계없음: 위의 어느 칸의 설명에도 맞지 않는 제목
지킬 것:
- 뉴스 제목의 대부분은 어느 칸에도 맞지 않는다. 그런 제목은 "관계없음"을 고른다.
- 칸의 이름이 넓어 보여도 설명에 적힌 것만 그 칸이다. 비슷해 보이는 다른 산업의 제목은 "관계없음"이다.
- 회사 이름만 보고 고르지 않는다. 제목이 다루는 일이 무엇인지 본다.
JSON으로만 답한다."""

MEASURED_YES_NO_SYSTEM = """\
너는 뉴스 제목이 어떤 주식 테마의 기사인지 가리는 일을 한다.
제목 하나를 받으면 그 제목이 "태양광" 테마의 기사인지 답한다.
"태양광" 테마: 태양광 발전. 태양전지 셀, 모듈, 패널, 폴리실리콘, 인버터
다른 테마(풍력, 수력, 태양열, 천연에너지 일반, 다른 에너지)의 기사, \
에너지 전반을 뭉뚱그린 기사, 에너지와 관계없는 기사는 "아니오"다.
JSON으로만 답한다."""


def test_the_real_bucket_prompt_filled_with_the_real_traps_is_the_measured_text():
    settings = load_settings(CONFIGS)
    prompt = load_theme_prompt(settings.theme_bucket_prompt_file, settings.theme.bucket_prompt_version)
    for number in (1, 2):
        trap_set = load_theme_traps(settings.theme_traps_file(number))
        question = bucket_question(prompt, trap_set.group, trap_set.target)
        assert question.system == MEASURED_BUCKET_SYSTEM
        assert question.user == "제목: {title}"
        assert question.choices == ("태양광", "풍력", "수력", "태양열", "천연에너지 일반", "다른 에너지", "관계없음")
        assert question.kept_choice == "태양광"


def test_the_real_yes_no_prompt_filled_with_the_real_traps_is_the_measured_text():
    settings = load_settings(CONFIGS)
    prompt = load_theme_prompt(settings.theme_yes_no_prompt_file, settings.theme.yes_no_prompt_version)
    for number in (1, 2):
        trap_set = load_theme_traps(settings.theme_traps_file(number))
        question = yes_no_question(prompt, trap_set.group, trap_set.target)
        assert question.system == MEASURED_YES_NO_SYSTEM
        assert (question.user, question.choices, question.kept_choice) == ("제목: {title}", (YES, NO), YES)


def test_the_second_bucket_prompt_filled_with_the_real_buckets_is_the_measured_text():
    settings = load_settings(CONFIGS)
    prompt = load_theme_prompt(CONFIGS / "prompts" / "theme_bucket_p2.toml", 2)
    question = bucket_question(prompt, load_theme_traps(settings.theme_traps_file(1)).group, "태양광")
    assert question.system == MEASURED_BUCKET_SYSTEM_2
    assert question.user == "제목: {title}"
