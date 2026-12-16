from pathlib import Path

import pytest

from kmec.domain.settings import CONFIG_DIR_ENV, InvalidSettings, find_config_dir, load_settings


def make_configs(tmp_path, base='[paths]\ndata_dir = "data"\n', local=None):
    configs = tmp_path / "repo" / "configs"
    configs.mkdir(parents=True)
    (configs / "base.toml").write_text(base, encoding="utf-8")
    if local is not None:
        (configs / "local.toml").write_text(local, encoding="utf-8")
    return configs


def test_relative_data_dir_is_under_the_repository(tmp_path):
    configs = make_configs(tmp_path)
    settings = load_settings(configs)
    assert settings.data_dir == (tmp_path / "repo" / "data").resolve()
    assert settings.categories_file == configs.resolve() / "categories.toml"
    assert settings.split_file == configs.resolve() / "split.toml"
    assert settings.raw_dir == settings.data_dir / "raw"
    assert settings.db_file == settings.data_dir / "kmec.db"


def test_local_file_overrides_base(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    configs = make_configs(tmp_path, local=f"[paths]\ndata_dir = '{elsewhere.as_posix()}'\n")
    assert load_settings(configs).data_dir == elsewhere.resolve()


@pytest.mark.parametrize("local", [
    '[paths]\ndatadir = "x"\n',     # 오타: base에 없는 항목
    '[path]\ndata_dir = "x"\n',     # 오타: base에 없는 표
    'paths = "x"\n',                # 표가 아님
])
def test_local_file_cannot_add_unknown_names(tmp_path, local):
    """오타가 조용히 무시되면 엉뚱한 폴더에 자료가 쌓인다."""
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=local))


@pytest.mark.parametrize("base", [
    "",                                # paths 없음
    "[paths]\n",                       # data_dir 없음
    '[paths]\ndata_dir = ""\n',        # 빈 값
    "[paths]\ndata_dir = 3\n",         # 글자가 아님
])
def test_base_must_define_data_dir(tmp_path, base):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, base=base))


def test_config_dir_comes_from_the_environment_first(tmp_path):
    configs = make_configs(tmp_path)
    found = find_config_dir(env={CONFIG_DIR_ENV: str(configs)}, cwd=tmp_path)
    assert found == configs.resolve()


def test_config_dir_defaults_to_configs_under_the_working_folder(tmp_path):
    configs = make_configs(tmp_path)
    assert find_config_dir(env={}, cwd=tmp_path / "repo") == configs.resolve()


def test_missing_config_dir_is_an_error(tmp_path):
    with pytest.raises(InvalidSettings):
        find_config_dir(env={}, cwd=tmp_path)
    with pytest.raises(InvalidSettings):
        find_config_dir(env={CONFIG_DIR_ENV: str(tmp_path / "nowhere")}, cwd=Path.cwd())
