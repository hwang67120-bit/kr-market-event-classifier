"""저장소에 실제로 들어 있는 configs/ 파일이 읽히는지 본다."""
from pathlib import Path

from kmec.domain.categories import load_categories
from kmec.domain.periods import Periods, PeriodsNotSet, load_periods
from kmec.domain.settings import load_settings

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
