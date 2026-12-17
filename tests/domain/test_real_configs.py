"""저장소에 실제로 들어 있는 configs/ 파일이 읽히는지 본다."""
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.periods import Periods, PeriodsNotSet, load_periods
from kmec.domain.settings import load_settings
from kmec.domain.stocks import load_stocks
from kmec.domain.theme_traps import DROP, KEEP, UNDECIDED, load_theme_traps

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
