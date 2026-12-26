from dataclasses import replace
from pathlib import Path

import pytest

from kmec.domain.settings import (
    CONFIG_DIR_ENV,
    InvalidSettings,
    MissingSecret,
    find_config_dir,
    load_settings,
    read_env_file,
    secret,
)

BASE = """
[paths]
data_dir = "data"

[llm]
base_url = "http://127.0.0.1:11434"
model = "qwen2.5:latest"
prompt_version = 1
num_ctx = 2048
max_output_tokens = 40
explained_max_output_tokens = 200
timeout_seconds = 120
attempts = 3
retry_wait_seconds = 10
keep_alive_seconds = 60
first_question = "첫 물음"

[dart]
min_interval_seconds = 1.0
page_count = 100
timeout_seconds = 30
attempts = 3
corp_classes = ["Y", "K"]
max_requests_per_run = 2000

[naver]
min_interval_seconds = 1.0
page_size = 100
timeout_seconds = 30
attempts = 3
max_pages_per_stock = 3
max_requests_per_run = 100
max_requests_per_day = 1000

[theme]
bucket_prompt_version = 1
yes_no_prompt_version = 1
confirm_model = "qwen2.5:latest"
embedding_model = "bge-m3"

[helper]
prompt_version = 1
max_output_tokens = 200
max_tool_calls = 3
rows_shown = 10
max_news_requests = 200
max_filing_pages = 20
max_filing_requests = 400

[tags]
prompt_version = 1
method = "C"

[market_index]
min_interval_seconds = 1.0
timeout_seconds = 30
attempts = 3
names = ["코스피", "코스닥"]
max_requests = 100
"""


def make_configs(tmp_path, base=BASE, local=None):
    configs = tmp_path / "repo" / "configs"
    configs.mkdir(parents=True)
    (configs / "base.toml").write_text(base, encoding="utf-8")
    if local is not None:
        (configs / "local.toml").write_text(local, encoding="utf-8")
    return configs


# ── 견본 자료 ─────────────────────────────────────────────────────────────────

def test_demo_settings_keep_demo_data_apart_from_real_data(tmp_path):
    settings = load_settings(make_configs(tmp_path))
    demo = settings.for_demo()
    assert demo.data_dir == settings.data_dir / "demo"
    assert demo.raw_dir == settings.data_dir / "demo" / "raw"
    assert demo.db_file == settings.data_dir / "demo" / "kmec.db"
    assert (demo.raw_dir, demo.db_file) != (settings.raw_dir, settings.db_file)


def test_demo_settings_change_nothing_but_the_data_folder(tmp_path):
    settings = load_settings(make_configs(tmp_path))
    demo = settings.for_demo()
    assert (demo.config_dir, demo.dart, demo.rules_file) == (settings.config_dir, settings.dart, settings.rules_file)
    assert settings.data_dir.name == "data"   # 원래 설정은 그대로다


def test_demo_filings_file_is_in_the_config_folder(tmp_path):
    configs = make_configs(tmp_path)
    assert load_settings(configs).demo_filings_file == configs.resolve() / "demo_filings.toml"


# ── 경로 ──────────────────────────────────────────────────────────────────────

def test_relative_data_dir_is_under_the_repository(tmp_path):
    configs = make_configs(tmp_path)
    settings = load_settings(configs)
    repo = (tmp_path / "repo").resolve()
    assert settings.repo_dir == repo
    assert settings.data_dir == repo / "data"
    assert settings.categories_file == configs.resolve() / "categories.toml"
    assert settings.split_file == configs.resolve() / "split.toml"
    assert settings.explanations_file == configs.resolve() / "explanations.toml"
    assert settings.rules_file == configs.resolve() / "label_rules.toml"
    assert settings.stocks_file == configs.resolve() / "stocks.toml"
    assert settings.news_traps_file == configs.resolve() / "news_traps.toml"
    assert settings.prompt_file == configs.resolve() / "prompts" / "label_p1.toml"
    assert settings.raw_dir == settings.data_dir / "raw"
    assert settings.db_file == settings.data_dir / "kmec.db"
    assert settings.env_file == repo / ".env"


def test_local_file_overrides_base(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    configs = make_configs(tmp_path, local=f"[paths]\ndata_dir = '{elsewhere.as_posix()}'\n")
    assert load_settings(configs).data_dir == elsewhere.resolve()


def test_local_file_overrides_one_value_and_keeps_the_rest(tmp_path):
    settings = load_settings(make_configs(tmp_path, local="[dart]\nmin_interval_seconds = 2.5\n"))
    assert settings.dart.min_interval_seconds == 2.5
    assert settings.dart.page_count == 100


@pytest.mark.parametrize("local", [
    '[paths]\ndatadir = "x"\n',            # 오타: base에 없는 항목
    '[path]\ndata_dir = "x"\n',            # 오타: base에 없는 표
    'paths = "x"\n',                       # 표가 아님
    "[dart]\nmin_interval = 2\n",          # 오타
])
def test_local_file_cannot_add_unknown_names(tmp_path, local):
    """오타가 조용히 무시되면 엉뚱한 폴더에 자료가 쌓이거나 설정이 안 먹는다."""
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=local))


@pytest.mark.parametrize("base", [
    "",                                                        # 아무것도 없음
    BASE.replace('data_dir = "data"\n', ""),                   # data_dir 없음
    BASE.replace('data_dir = "data"', 'data_dir = ""'),        # 빈 값
    BASE.replace('data_dir = "data"', "data_dir = 3"),         # 글자가 아님
    BASE.split("[dart]")[0],                                   # [dart] 없음
    BASE.replace("page_count = 100\n", ""),                    # dart 항목 하나 빠짐
    BASE.split("[naver]")[0],                                  # [naver] 없음
    BASE.replace("page_size = 100\n", ""),                     # naver 항목 하나 빠짐
    BASE.replace('[llm]', '[lm]'),                             # [llm] 없음
    BASE.replace("num_ctx = 2048\n", ""),                      # llm 항목 하나 빠짐
    BASE.replace("num_ctx = 2048\n", "num_ctx = 2048\nnum_gpu = 1\n"),   # llm에 모르는 항목
    BASE + "extra = 1\n",                                      # naver에 모르는 항목
    BASE.replace("corp_classes", "extra = 1\ncorp_classes"),   # dart에 모르는 항목
    BASE + "\n[news]\nx = 1\n",                                # 모르는 표
])
def test_base_must_be_complete_and_known(tmp_path, base):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, base=base))


# ── DART 설정의 범위 ──────────────────────────────────────────────────────────

def test_dart_settings_are_read(tmp_path):
    dart = load_settings(make_configs(tmp_path)).dart
    assert dart.min_interval_seconds == 1.0
    assert dart.page_count == 100
    assert dart.timeout_seconds == 30
    assert dart.attempts == 3
    assert dart.corp_classes == ("Y", "K")
    assert dart.max_requests_per_run == 2000


@pytest.mark.parametrize("line", [
    "min_interval_seconds = 0.4",        # 초당 두 번보다 잦음
    "min_interval_seconds = 0",
    'min_interval_seconds = "1"',
    "page_count = 101",                  # DART 최대값 초과
    "page_count = 0",
    "page_count = 50.5",
    "timeout_seconds = 0",
    "attempts = 0",
    "attempts = true",
    "max_requests_per_run = 20001",      # 하루 한도 초과
    "max_requests_per_run = 0",
    "corp_classes = []",
    'corp_classes = ["Y", "Y"]',         # 겹침
    'corp_classes = ["Y", "X"]',         # 없는 시장
    'corp_classes = "Y"',                # 목록이 아님
])
def test_out_of_range_dart_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=f"[dart]\n{line}\n"))


# ── 네이버 설정의 범위 ────────────────────────────────────────────────────────

def test_naver_settings_are_read(tmp_path):
    naver = load_settings(make_configs(tmp_path)).naver
    assert (naver.min_interval_seconds, naver.page_size, naver.timeout_seconds) == (1.0, 100, 30)
    assert (naver.attempts, naver.max_pages_per_stock) == (3, 3)
    assert (naver.max_requests_per_run, naver.max_requests_per_day) == (100, 1000)


@pytest.mark.parametrize("line", [
    "min_interval_seconds = 0.4",        # 초당 두 번보다 잦음
    'min_interval_seconds = "1"',
    "page_size = 101",                   # 네이버 최대값 초과
    "page_size = 0",
    "page_size = 50.5",
    "timeout_seconds = 0",
    "attempts = 0",
    "attempts = 11",
    "max_pages_per_stock = 11",          # 네이버는 한 검색어에 10쪽(1,000건)까지만 준다
    "max_pages_per_stock = 0",
    "max_requests_per_day = 25001",      # 무료로 부를 수 있는 하루 횟수 초과
    "max_requests_per_day = 0",
    "max_requests_per_day = true",
    "max_requests_per_run = 0",
    "max_requests_per_run = 1001",       # 하루 치(1000)보다 많음
    "max_requests_per_day = 99",         # 실행 한 번 치(100)보다 적음
])
def test_out_of_range_naver_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=f"[naver]\n{line}\n"))


@pytest.mark.parametrize("lines, expected", [
    ("max_requests_per_day = 25000\nmax_requests_per_run = 25000", (25000, 25000)),   # 무료 한도 끝까지
    ("max_requests_per_day = 1\nmax_requests_per_run = 1", (1, 1)),
    ("max_pages_per_stock = 10\npage_size = 1", (100, 1000)),
])
def test_naver_values_at_the_edges_are_accepted(tmp_path, lines, expected):
    naver = load_settings(make_configs(tmp_path, local=f"[naver]\n{lines}\n")).naver
    assert (naver.max_requests_per_run, naver.max_requests_per_day) == expected


# ── LLM 설정의 범위 ───────────────────────────────────────────────────────────

def test_llm_settings_are_read(tmp_path):
    llm = load_settings(make_configs(tmp_path)).llm
    assert (llm.base_url, llm.model, llm.prompt_version) == ("http://127.0.0.1:11434", "qwen2.5:latest", 1)
    assert (llm.num_ctx, llm.max_output_tokens, llm.timeout_seconds) == (2048, 40, 120)
    assert llm.explained_max_output_tokens == 200
    assert (llm.attempts, llm.retry_wait_seconds, llm.keep_alive_seconds) == (3, 10, 60)
    assert llm.first_question == "첫 물음"


def test_another_computers_llm_address_goes_in_the_local_file(tmp_path):
    local = '[llm]\nbase_url = "http://192.168.0.7:11434"\nprompt_version = 2\n'
    settings = load_settings(make_configs(tmp_path, local=local))
    assert settings.llm.base_url == "http://192.168.0.7:11434"
    assert settings.llm.model == "qwen2.5:latest"                  # 적지 않은 값은 그대로
    assert settings.prompt_file.name == "label_p2.toml"            # 프롬프트 판을 따라간다


@pytest.mark.parametrize("line", [
    'base_url = "127.0.0.1:11434"',              # http:// 없음
    'base_url = "http://127.0.0.1:11434/"',      # 끝에 /
    'base_url = "http://127.0.0.1:11434/api"',   # 경로가 붙음
    'base_url = "ftp://127.0.0.1"',
    'base_url = ""',
    "base_url = 11434",
    'model = ""',
    'model = "qwen 2.5"',                        # 빈칸
    "model = 7",
    "prompt_version = 0",
    'prompt_version = "1"',
    "num_ctx = 256",                             # 너무 작음
    "num_ctx = 2048.0",
    "max_output_tokens = 4",
    "max_output_tokens = 1000",
    "explained_max_output_tokens = 4",
    "explained_max_output_tokens = 2000",
    "explained_max_output_tokens = 200.0",
    "timeout_seconds = 0",
    "attempts = 0",
    "attempts = 11",
    "retry_wait_seconds = -1",
    "keep_alive_seconds = -1",
    "keep_alive_seconds = 1.5",
    "keep_alive_seconds = true",
    'first_question = ""',
    'first_question = "   "',                   # 빈칸뿐
    'first_question = "첫 줄\\n둘째 줄"',         # 두 줄
    f'first_question = "{"가" * 201}"',        # 너무 김
    "first_question = 7",
])
def test_out_of_range_llm_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=f"[llm]\n{line}\n"))


def test_an_https_address_and_a_host_name_are_fine(tmp_path):
    local = '[llm]\nbase_url = "https://gpu-pc.local"\n'
    assert load_settings(make_configs(tmp_path, local=local)).llm.base_url == "https://gpu-pc.local"


# ── 설정 폴더 찾기 ────────────────────────────────────────────────────────────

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


# ── 비밀 값 ───────────────────────────────────────────────────────────────────

VALUE = "시험용-값-0123456789"


def env_file(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_env_file_lines(tmp_path):
    path = env_file(tmp_path, "\n".join([
        "# 설명 줄",
        "",
        "A=1",
        "  B = 둘 ",
        'C="따옴표 안"',
        "D='작은따옴표'",
        "E=",
        "F=a=b",
        "등호 없는 줄",
    ]))
    assert read_env_file(path) == {
        "A": "1", "B": "둘", "C": "따옴표 안", "D": "작은따옴표", "E": "", "F": "a=b"}


def test_missing_env_file_is_empty(tmp_path):
    assert read_env_file(tmp_path / "없음") == {}


def test_secret_prefers_the_environment(tmp_path):
    path = env_file(tmp_path, "KEY=파일의 값\n")
    assert secret("KEY", env={"KEY": VALUE}, env_file=path) == VALUE


def test_secret_falls_back_to_the_env_file(tmp_path):
    path = env_file(tmp_path, f"KEY={VALUE}\n")
    assert secret("KEY", env={}, env_file=path) == VALUE
    assert secret("KEY", env={"KEY": ""}, env_file=path) == VALUE   # 빈 환경 변수는 없는 것으로


@pytest.mark.parametrize("text", ["", "KEY=\n", "KEY=   \n", "OTHER=x\n"])
def test_missing_secret_names_the_variable_only(tmp_path, text):
    path = env_file(tmp_path, text + f"UNRELATED={VALUE}\n")
    with pytest.raises(MissingSecret) as caught:
        secret("KEY", env={"UNRELATED": VALUE}, env_file=path)
    assert "KEY" in str(caught.value)
    assert VALUE not in str(caught.value)


def test_secret_without_an_env_file(tmp_path):
    with pytest.raises(MissingSecret):
        secret("KEY", env={})


# ── 테마 설정 ─────────────────────────────────────────────────────────────────

def test_theme_settings_are_read(tmp_path):
    theme = load_settings(make_configs(tmp_path)).theme
    assert (theme.bucket_prompt_version, theme.yes_no_prompt_version, theme.embedding_model) == (1, 1, "bge-m3")
    assert theme.confirm_model == "qwen2.5:latest"


def test_the_confirming_model_is_asked_with_the_same_values_as_the_labeling_model(tmp_path):
    settings = load_settings(make_configs(tmp_path, local='[theme]\nconfirm_model = "other-model:2b"\n'))
    assert settings.confirm_llm == replace(settings.llm, model="other-model:2b")
    assert settings.llm.model != "other-model:2b"                 # 칸을 고르는 모델은 그대로다


def test_theme_files_follow_the_settings(tmp_path):
    local = "[theme]\nbucket_prompt_version = 2\nyes_no_prompt_version = 3\n"
    configs = make_configs(tmp_path, local=local)
    settings = load_settings(configs)
    assert settings.theme_bucket_prompt_file == configs / "prompts" / "theme_bucket_p2.toml"
    assert settings.theme_yes_no_prompt_file == configs / "prompts" / "theme_yes_no_p3.toml"
    assert settings.theme_traps_file(2) == configs / "theme_traps_2.toml"
    assert settings.real_title_traps_file(1) == configs / "real_title_traps_1.toml"
    assert settings.results_dir == configs.parent / "results"


@pytest.mark.parametrize("line", [
    "bucket_prompt_version = 0",
    'bucket_prompt_version = "1"',
    "yes_no_prompt_version = 1.5",
    "yes_no_prompt_version = true",
    'embedding_model = ""',
    'embedding_model = "bge m3"',     # 빈칸
    "embedding_model = 3",
    'confirm_model = ""',
    'confirm_model = "qwen 2.5"',     # 빈칸
    "confirm_model = false",
])
def test_out_of_range_theme_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=f"[theme]\n{line}\n"))


@pytest.mark.parametrize("base", [
    BASE.split("[theme]")[0],                                              # [theme] 없음
    BASE.replace('embedding_model = "bge-m3"\n', ""),                      # 항목 하나 빠짐
    BASE.replace('confirm_model = "qwen2.5:latest"\n', ""),               # 확인하는 모델이 빠짐
    BASE.replace('embedding_model = "bge-m3"\n', 'embedding_model = "bge-m3"\ntarget = "x"\n'),   # 모르는 항목
])
def test_the_theme_table_must_be_complete_and_exact(tmp_path, base):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, base=base))


# ── 태그 붙이기 설정 ──────────────────────────────────────────────────────────

def test_tag_settings_are_read_and_name_the_prompt_and_answer_files(tmp_path):
    settings = load_settings(make_configs(tmp_path, local='[tags]\nprompt_version = 2\nmethod = "D"\n'))
    assert (settings.tags.prompt_version, settings.tags.method) == (2, "D")
    assert settings.tag_prompt_file == settings.config_dir / "prompts" / "tag_p2.toml"
    assert settings.tags_file == settings.config_dir / "tags.toml"
    assert settings.tag_answers_file(3) == settings.config_dir / "tag_answers_3.toml"
    assert settings.chat_words_file == settings.config_dir / "chat_words.toml"


@pytest.mark.parametrize("line", ['method = "Z"', 'method = "c"', "method = 3", "prompt_version = 0",
                                  "prompt_version = 1.5", 'prompt_version = "1"'])
def test_out_of_range_tag_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, local=f"[tags]\n{line}\n"))


@pytest.mark.parametrize("base", [
    BASE.split("[tags]")[0],                                    # [tags] 없음
    BASE.replace('method = "C"\n', ""),                         # 항목 하나 빠짐
    BASE.replace('method = "C"\n', 'method = "C"\nextra = 1\n'),   # 모르는 항목
])
def test_the_tags_table_must_be_complete_and_exact(tmp_path, base):
    with pytest.raises(InvalidSettings):
        load_settings(make_configs(tmp_path, base=base))


# ── 도우미 설정 ───────────────────────────────────────────────────────────────

def test_helper_settings_are_read_and_name_the_prompt_and_trap_files(tmp_path):
    settings = load_settings(make_configs(tmp_path, local="[helper]\nprompt_version = 2\nrows_shown = 5\n"))
    helper = settings.helper
    assert (helper.prompt_version, helper.max_output_tokens, helper.max_tool_calls, helper.rows_shown,
            helper.max_news_requests, helper.max_filing_pages, helper.max_filing_requests) == (
        2, 200, 3, 5, 200, 20, 400)
    assert settings.helper_prompt_file == settings.config_dir / "prompts" / "helper_p2.toml"
    assert settings.helper_advice_words_file == settings.config_dir / "helper_advice_words.toml"


def test_each_set_of_helper_traps_has_its_own_file(tmp_path):
    settings = load_settings(make_configs(tmp_path))
    assert settings.helper_traps_file(1) == settings.config_dir / "helper_traps.toml"
    assert settings.helper_traps_file(2) == settings.config_dir / "helper_traps_2.toml"
    assert settings.helper_traps_file(3) == settings.config_dir / "helper_traps_3.toml"


def test_the_corp_code_file_is_in_the_data_folder_and_the_demo_data_have_their_own(tmp_path):
    settings = load_settings(make_configs(tmp_path))
    assert settings.corp_codes_file == settings.data_dir / "dart_corp_codes.zip"
    assert settings.for_demo().corp_codes_file == settings.data_dir / "demo" / "dart_corp_codes.zip"


@pytest.mark.parametrize("line", [
    "prompt_version = 1", "prompt_version = 999", "max_output_tokens = 50", "max_output_tokens = 2000",
    "max_tool_calls = 1", "max_tool_calls = 5", "rows_shown = 1", "rows_shown = 100",
    "max_news_requests = 1", "max_news_requests = 25000", "max_filing_requests = 1", "max_filing_requests = 20000",
    "max_filing_pages = 1", "max_filing_pages = 100",
])
def test_helper_values_at_the_edges_are_accepted(tmp_path, line):
    load_settings(make_configs(tmp_path, local=f"[helper]\n{line}\n"))


@pytest.mark.parametrize("line", [
    "prompt_version = 0", "prompt_version = 1000", "max_output_tokens = 49", "max_output_tokens = 2001",
    "max_tool_calls = 0", "max_tool_calls = 6", "rows_shown = 0", "rows_shown = 101",
    "max_news_requests = 0", "max_news_requests = 25001", "rows_shown = 2.5", 'max_tool_calls = "3"',
    "max_news_requests = true", "max_filing_requests = 0", "max_filing_requests = 20001", "max_filing_pages = 0",
    "max_filing_pages = 101", "max_filing_pages = 1.5",
])
def test_out_of_range_helper_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings, match="helper"):
        load_settings(make_configs(tmp_path, local=f"[helper]\n{line}\n"))


@pytest.mark.parametrize("base", [
    BASE.replace("[helper]\nprompt_version = 1\nmax_output_tokens = 200\nmax_tool_calls = 3\nrows_shown = 10\n"
                 "max_news_requests = 200\nmax_filing_pages = 20\nmax_filing_requests = 400\n", ""),   # [helper] 없음
    BASE.replace("rows_shown = 10\n", ""),                                          # 항목 하나 빠짐
    BASE.replace("rows_shown = 10\n", "rows_shown = 10\nextra = 1\n"),            # 모르는 항목
])
def test_the_helper_table_must_be_complete_and_exact(tmp_path, base):
    assert base != BASE
    with pytest.raises(InvalidSettings, match="helper"):
        load_settings(make_configs(tmp_path, base=base))


# ── 지수 ──────────────────────────────────────────────────────────────────────

MARKET_INDEX_TABLE = """[market_index]
min_interval_seconds = 1.0
timeout_seconds = 30
attempts = 3
names = ["코스피", "코스닥"]
max_requests = 100
"""


def test_market_index_settings_are_read(tmp_path):
    assert MARKET_INDEX_TABLE in BASE
    market_index = load_settings(make_configs(tmp_path)).market_index
    assert (market_index.min_interval_seconds, market_index.timeout_seconds, market_index.attempts) == (1.0, 30, 3)
    assert (market_index.names, market_index.max_requests) == (("코스피", "코스닥"), 100)


def test_the_local_file_can_change_one_market_index_value(tmp_path):
    settings = load_settings(make_configs(tmp_path, local='[market_index]\nnames = ["코스피 200"]\n'))
    assert settings.market_index.names == ("코스피 200",) and settings.market_index.max_requests == 100


@pytest.mark.parametrize("line", [
    "min_interval_seconds = 0.5", "min_interval_seconds = 3600", "timeout_seconds = 1", "timeout_seconds = 600",
    "attempts = 1", "attempts = 10", "max_requests = 1", "max_requests = 1000", 'names = ["코스피"]',
])
def test_market_index_values_at_the_edges_are_accepted(tmp_path, line):
    load_settings(make_configs(tmp_path, local=f"[market_index]\n{line}\n"))


@pytest.mark.parametrize("line", [
    "min_interval_seconds = 0.49", "min_interval_seconds = 3601", 'min_interval_seconds = "1"',
    "timeout_seconds = 0.9", "timeout_seconds = 601", "attempts = 0", "attempts = 11", "attempts = 1.5",
    "max_requests = 0", "max_requests = 1001", "max_requests = true", "max_requests = 2.5",
    "names = []", 'names = ["코스피", "코스피"]', 'names = [""]', 'names = [" 코스피"]', 'names = ["코스피 "]',
    'names = "코스피"', "names = [1]",
])
def test_out_of_range_market_index_values_are_rejected(tmp_path, line):
    with pytest.raises(InvalidSettings, match="market_index"):
        load_settings(make_configs(tmp_path, local=f"[market_index]\n{line}\n"))


@pytest.mark.parametrize("base", [
    BASE.replace(MARKET_INDEX_TABLE, ""),                                          # [market_index] 없음
    BASE.replace("max_requests = 100\n", ""),                                      # 항목 하나 빠짐
    BASE.replace("max_requests = 100\n", "max_requests = 100\nextra = 1\n"),      # 모르는 항목
])
def test_the_market_index_table_must_be_complete_and_exact(tmp_path, base):
    assert base != BASE
    with pytest.raises(InvalidSettings, match="market_index"):
        load_settings(make_configs(tmp_path, base=base))
