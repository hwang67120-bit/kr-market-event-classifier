"""저장소에 실제로 들어 있는 configs/ 파일이 읽히는지 본다."""
import re
from collections import Counter
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.explanations import FULL, NOT_NEEDED, SOURCE_CHECKS, load_explanations
from kmec.domain.periods import Periods, PeriodsNotSet, load_periods
from kmec.domain.real_title_traps import SEEN, UNDECIDED as NO_ANSWER, UNSEEN, load_real_title_traps, require_answers_in
from kmec.domain.settings import load_settings
from kmec.domain.stocks import load_stocks
from kmec.domain.theme_traps import DROP, KEEP, UNDECIDED, load_theme_traps
from kmec.label.rules import load_rules

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_real_settings_load_and_data_dir_is_ignored_by_git():
    settings = load_settings(CONFIGS)
    assert settings.config_dir == CONFIGS
    # 기본 자료 폴더는 저장소의 data/ 이고, .gitignore가 막는 이름이어야 한다.
    assert settings.data_dir == CONFIGS.parent / "data"


def test_real_categories_load():
    categories = load_categories(load_settings(CONFIGS).categories_file)
    assert categories.version >= 1
    assert categories.fallback == "other"
    assert len(categories.keys) >= 2


def test_real_explanations_cover_every_real_category():
    settings = load_settings(CONFIGS)
    categories = load_categories(settings.categories_file)
    explanations = load_explanations(settings.explanations_file, categories)
    assert [explanation.category for explanation in explanations.explanations] == list(categories.keys)
    assert explanations.category_version == categories.version
    assert explanations.of(categories.fallback).source_check == NOT_NEEDED
    for explanation in explanations.explanations:
        assert explanation.source_check in SOURCE_CHECKS
        # 다 확인했다고 적은 설명이 아니면, 무엇을 확인하지 못했는지 적혀 있어야 한다.
        assert explanation.source_check == FULL or explanation.source_note


MADE_UP_COMPANY = "가나다"   # 예시에 쓰는 지어낸 회사 이름의 앞머리


def test_real_examples_are_made_up_and_do_not_name_a_real_stock():
    settings = load_settings(CONFIGS)
    explanations = load_explanations(settings.explanations_file, load_categories(settings.categories_file))
    real_names = [name for stock in load_stocks(settings.stocks_file) for name in stock.names]
    for explanation in explanations.explanations:
        assert MADE_UP_COMPANY in explanation.example, explanation.category
        named = [name for name in real_names if name in explanation.example or name in explanation.easy]
        assert not named, (explanation.category, named)


def test_real_examples_do_not_fall_under_another_category_by_the_rules():
    """예시 제목을 규칙 라벨에 넣으면 그 범주가 나오거나, 아무 규칙에도 걸리지 않아야 한다.

    예시가 다른 범주의 낱말을 담고 있으면(예: 합병 예시에 "소송") 읽는 사람이 범주를 헷갈린다.
    """
    settings = load_settings(CONFIGS)
    categories = load_categories(settings.categories_file)
    rules = load_rules(settings.rules_file, categories)
    explanations = load_explanations(settings.explanations_file, categories)
    caught_by_a_rule = 0
    for explanation in explanations.explanations:
        by_rule = rules.match(explanation.example)
        assert by_rule.category in (explanation.category, categories.fallback), (explanation.category, by_rule)
        caught_by_a_rule += by_rule.keyword is not None
    assert caught_by_a_rule >= 6     # 예시 대부분은 규칙의 낱말을 담고 있다 (지금 9개 가운데 6개)


def test_real_split_file_is_either_unset_or_valid():
    try:
        periods = load_periods(load_settings(CONFIGS).split_file)
    except PeriodsNotSet:
        return  # 아직 정하지 않은 상태. 잘못 적힌 파일이면 다른 오류가 나서 실패한다.
    assert isinstance(periods, Periods)


def test_real_stock_list_loads_and_fits_in_one_run():
    settings = load_settings(CONFIGS)
    stocks = load_stocks(settings.stocks_file)
    assert len(stocks) >= 1
    # 종목마다 쪽 수 상한까지 받아도 실행 한 번의 요청 수 상한을 넘지 않아야 끝까지 돈다.
    assert len(stocks) * settings.naver.max_pages_per_stock <= settings.naver.max_requests_per_run


def test_real_naver_limits_stay_far_below_the_free_quota():
    naver = load_settings(CONFIGS).naver
    assert naver.max_requests_per_day <= 25000 // 10      # 무료로 부를 수 있는 하루 횟수의 10분의 1 이하


def test_real_theme_traps_load_with_the_counts_the_design_reports():
    """docs/design.md 18번의 숫자는 한 벌에 진짜 14, 가짜 33, 답을 정하지 않은 것 7을 두고 낸 것이다."""
    settings = load_settings(CONFIGS)
    for number in (1, 2):
        trap_set = load_theme_traps(settings.theme_traps_file(number))
        assert trap_set.target == "태양광"
        assert [trap_set.count(expect) for expect in (KEEP, DROP, UNDECIDED)] == [14, 33, 7]


def test_the_two_real_theme_trap_sets_differ_only_in_their_titles():
    settings = load_settings(CONFIGS)
    first, second = (load_theme_traps(settings.theme_traps_file(number)) for number in (1, 2))
    assert (first.group, first.target_words) == (second.group, second.target_words)
    assert [(trap.kind, trap.expect) for trap in first.traps] == [(trap.kind, trap.expect) for trap in second.traps]
    assert not {trap.title for trap in first.traps} & {trap.title for trap in second.traps}


def test_the_real_title_traps_load_with_the_counts_the_design_reports():
    """docs/design.md 20번의 숫자는 보는 쪽 495개, 안 보는 쪽 337개를 두고 낸 것이다."""
    settings = load_settings(CONFIGS)
    trap_set = load_real_title_traps(settings.real_title_traps_file(1))
    require_answers_in(trap_set, load_theme_traps(settings.theme_traps_file(trap_set.themes_from_traps)).group.choices)
    assert Counter((trap.part, trap.answer) for trap in trap_set.traps) == {
        (SEEN, "관계없음"): 494, (SEEN, NO_ANSWER): 1,
        (UNSEEN, "관계없음"): 320, (UNSEEN, NO_ANSWER): 9,
        (UNSEEN, "태양광"): 3, (UNSEEN, "천연에너지 일반"): 1, (UNSEEN, "원자력·수소"): 4,
    }


def test_the_real_title_traps_hold_document_numbers_and_no_titles():
    """받은 제목은 저장소에 올리지 않는다. 파일에는 뉴스의 문서 번호만 있어야 한다."""
    trap_set = load_real_title_traps(load_settings(CONFIGS).real_title_traps_file(1))
    assert all(re.fullmatch(r"news:\d{6}:[0-9a-f]{16}", trap.doc_id) for trap in trap_set.traps)


def test_the_real_helper_request_limit_stays_far_below_the_free_quota():
    """새로 받아 찾기가 프로그램을 한 번 띄운 동안 쓰는 요청은 네이버 무료 한도(하루 25,000번)의 1% 아래다."""
    helper = load_settings(CONFIGS).helper
    assert helper.max_news_requests == 200 and helper.max_news_requests / 25000 < 0.01


def test_the_real_helper_dart_limits_stay_far_below_the_daily_quota():
    """공시를 새로 받아 찾기가 프로그램을 한 번 띄운 동안 쓰는 요청은 DART 하루 한도(20,000번)의 2%다."""
    helper = load_settings(CONFIGS).helper
    assert (helper.max_filing_requests, helper.max_filing_pages) == (400, 20)
    assert helper.max_filing_requests / 20000 <= 0.02 and helper.max_filing_pages <= helper.max_filing_requests


def test_the_real_helper_uses_the_second_prompt_and_its_files_are_there():
    settings = load_settings(CONFIGS)
    assert settings.helper.prompt_version == 2
    for file in (settings.helper_prompt_file, settings.helper_advice_words_file, settings.helper_traps_file(1),
                 settings.helper_traps_file(2)):
        assert file.is_file(), file


def test_the_real_market_index_settings_name_the_two_indexes_and_keep_requests_few():
    """지수는 물을 때 받는다. 지수 하나에 요청 한 번이라, 프로그램을 한 번 띄운 동안 100번이면 넉넉하다."""
    market_index = load_settings(CONFIGS).market_index
    assert market_index.names == ("코스피", "코스닥")
    assert market_index.max_requests == 100 and market_index.min_interval_seconds >= 1.0
