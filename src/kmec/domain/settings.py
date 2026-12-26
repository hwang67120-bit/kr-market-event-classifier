"""설정 읽기. 경로와 설정값은 configs/ 에서만 정한다 (docs/design.md 12번).

읽는 순서: configs/base.toml -> configs/local.toml (있으면 같은 이름의 값을 덮어씀).
비밀 값(인증키)은 설정 파일에 두지 않고 환경 변수나 .env 파일에서만 읽는다.
"""
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from kmec.domain.tags import TAG_METHODS

CONFIG_DIR_ENV = "KMEC_CONFIG_DIR"
DEMO_DATA_FOLDER = "demo"   # 견본 자료는 자료 폴더 안의 이 폴더에 따로 둔다

# DART가 정한 값 (개발가이드 '공시검색', 2026-12-16 확인)
_DART_CORP_CLASSES = {"Y", "K", "N", "E"}
_DART_MAX_PAGE_COUNT = 100
_DART_DAILY_LIMIT = 20000

# 네이버가 정한 값 (NAVER API HUB 문서 '뉴스 검색 결과 조회', 2026-12-17 확인)
_NAVER_MAX_PAGE_SIZE = 100
_NAVER_MAX_PAGES = 10          # 한 검색어로 1,000건까지만 준다 = 100건씩 10쪽
_NAVER_DAILY_LIMIT = 25000     # 무료로 부를 수 있는 하루 횟수. 매일 다 써도 한 달 한도(775,000건)를 넘지 않는다

_SERVER_URL = re.compile(r"https?://[A-Za-z0-9.\-]+(:[0-9]{1,5})?")   # 주소와 포트까지. 뒤에 경로를 붙이지 않는다
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/\-]*")
_MAX_FIRST_QUESTION_CHARS = 200


class InvalidSettings(ValueError):
    """설정 파일이 규칙에 맞지 않는다."""


class MissingSecret(RuntimeError):
    """필요한 비밀 값이 없다. 오류 글에는 이름만 적고 값은 적지 않는다."""


def _require_number(owner: object, table: str, name: str, low: float, high: float, *,
                    whole: bool) -> None:
    """설정값 하나가 정한 범위의 숫자인지 본다. whole이면 정수만 받는다."""
    value = getattr(owner, name)
    kinds = (int,) if whole else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
        raise InvalidSettings(f"{table}.{name}은 {low}~{high} 사이의 숫자여야 합니다: {value!r}")


@dataclass(frozen=True, slots=True)
class DartSettings:
    min_interval_seconds: float
    page_count: int
    timeout_seconds: float
    attempts: int
    corp_classes: tuple[str, ...]
    max_requests_per_run: int

    def __post_init__(self) -> None:
        def number(name: str, low: float, high: float, whole: bool) -> None:
            _require_number(self, "dart", name, low, high, whole=whole)

        # 초당 두 번을 넘지 않게 0.5초를 하한으로 둔다.
        number("min_interval_seconds", 0.5, 3600, whole=False)
        number("page_count", 1, _DART_MAX_PAGE_COUNT, whole=True)
        number("timeout_seconds", 1, 600, whole=False)
        number("attempts", 1, 10, whole=True)
        number("max_requests_per_run", 1, _DART_DAILY_LIMIT, whole=True)
        classes = self.corp_classes
        if not classes or len(set(classes)) != len(classes) or not set(classes) <= _DART_CORP_CLASSES:
            raise InvalidSettings(
                f"dart.corp_classes는 {sorted(_DART_CORP_CLASSES)} 중에서 겹치지 않게 고릅니다: {classes!r}"
            )


@dataclass(frozen=True, slots=True)
class NaverSettings:
    """네이버 뉴스 검색을 부를 때 쓰는 값. 요청 수 상한은 무료 한도 안에서만 쓰기 위한 것이다."""
    min_interval_seconds: float
    page_size: int               # 한 번에 받는 기사 수
    timeout_seconds: float
    attempts: int
    max_pages_per_stock: int
    max_requests_per_run: int
    max_requests_per_day: int    # 하루는 한국 날짜로 센다

    def __post_init__(self) -> None:
        def number(name: str, low: float, high: float, whole: bool) -> None:
            _require_number(self, "naver", name, low, high, whole=whole)

        number("min_interval_seconds", 0.5, 3600, whole=False)
        number("page_size", 1, _NAVER_MAX_PAGE_SIZE, whole=True)
        number("timeout_seconds", 1, 600, whole=False)
        number("attempts", 1, 10, whole=True)
        number("max_pages_per_stock", 1, _NAVER_MAX_PAGES, whole=True)
        number("max_requests_per_day", 1, _NAVER_DAILY_LIMIT, whole=True)
        # 실행 한 번이 하루 치보다 많이 보낼 수는 없다.
        number("max_requests_per_run", 1, self.max_requests_per_day, whole=True)


@dataclass(frozen=True, slots=True)
class LlmSettings:
    """Ollama에 물을 때 쓰는 값 (docs/design.md 8번)."""
    base_url: str
    model: str
    prompt_version: int
    num_ctx: int
    max_output_tokens: int
    explained_max_output_tokens: int   # 근거와 이유도 받는 프롬프트의 답 최대 길이
    timeout_seconds: float
    attempts: int
    retry_wait_seconds: float
    keep_alive_seconds: int
    first_question: str   # 모델을 올린 뒤 맨 처음에 늘 보내는 물음 (docs/troubleshooting.md 1번)

    def __post_init__(self) -> None:
        def number(name: str, low: float, high: float, whole: bool) -> None:
            _require_number(self, "llm", name, low, high, whole=whole)

        if not isinstance(self.base_url, str) or not _SERVER_URL.fullmatch(self.base_url):
            raise InvalidSettings(
                f"llm.base_url은 http://주소:포트 꼴이어야 합니다 (끝에 / 없이): {self.base_url!r}"
            )
        if not isinstance(self.model, str) or not _MODEL_NAME.fullmatch(self.model):
            raise InvalidSettings(f"llm.model은 모델 이름이어야 합니다: {self.model!r}")
        number("prompt_version", 1, 999, whole=True)
        number("num_ctx", 512, 32768, whole=True)
        number("max_output_tokens", 8, 512, whole=True)
        number("explained_max_output_tokens", 8, 1024, whole=True)
        number("timeout_seconds", 1, 3600, whole=False)
        number("attempts", 1, 10, whole=True)
        number("retry_wait_seconds", 0, 3600, whole=False)
        number("keep_alive_seconds", 0, 3600, whole=True)
        question = self.first_question
        if (not isinstance(question, str) or not question.strip() or "\n" in question
                or len(question) > _MAX_FIRST_QUESTION_CHARS):
            raise InvalidSettings(
                f"llm.first_question은 1~{_MAX_FIRST_QUESTION_CHARS}자의 한 줄짜리 글자여야 합니다: {question!r}"
            )


@dataclass(frozen=True, slots=True)
class ThemeSettings:
    """테마 가르기에 쓰는 값 (docs/design.md 18번). Ollama의 주소와 모델은 LlmSettings를 함께 쓴다."""
    bucket_prompt_version: int    # 칸 고르기 프롬프트의 판
    yes_no_prompt_version: int    # 예/아니오 프롬프트의 판. 테마 확인이 이 물음을 쓴다
    confirm_model: str            # 확인하는 모델: 테마 확인에서 예/아니오 물음에 답하는 모델 (docs/design.md 22번)
    embedding_model: str          # 글을 벡터(숫자 줄)로 바꾸는 모델. 견줄 때만 쓴다

    def __post_init__(self) -> None:
        for name in ("bucket_prompt_version", "yes_no_prompt_version"):
            _require_number(self, "theme", name, 1, 999, whole=True)
        for name in ("confirm_model", "embedding_model"):
            model = getattr(self, name)
            if not isinstance(model, str) or not _MODEL_NAME.fullmatch(model):
                raise InvalidSettings(f"theme.{name}은 모델 이름이어야 합니다: {model!r}")


@dataclass(frozen=True, slots=True)
class TagSettings:
    """태그 붙이기에 쓰는 값 (docs/design.md 23번). Ollama의 주소와 모델은 LlmSettings를 함께 쓴다."""
    prompt_version: int    # 태그 붙이기 프롬프트의 판
    method: str            # 태그를 붙이는 방식: A, B, C, D 가운데 하나 (kmec.label.tag_llm)

    def __post_init__(self) -> None:
        _require_number(self, "tags", "prompt_version", 1, 999, whole=True)
        if self.method not in TAG_METHODS:
            raise InvalidSettings(f"tags.method는 {list(TAG_METHODS)} 가운데 하나여야 합니다: {self.method!r}")


@dataclass(frozen=True, slots=True)
class HelperSettings:
    """공시·뉴스 도우미에 쓰는 값 (docs/design.md 27번). Ollama의 주소와 모델은 LlmSettings를 함께 쓴다."""
    prompt_version: int       # 도구 고르기 프롬프트의 판
    max_output_tokens: int    # 도구 고르기의 답 최대 길이(토큰)
    max_tool_calls: int       # 말 하나에 쓰는 도구 수의 상한
    rows_shown: int           # 답 하나에 보여 주는 공시·뉴스의 줄 수
    max_news_requests: int    # 프로그램을 한 번 띄운 동안, 새로 받아 찾기에 쓰는 네이버 요청 수의 상한
    max_filing_requests: int  # 프로그램을 한 번 띄운 동안, 새로 받아 찾기에 쓰는 DART 요청 수의 상한
    max_filing_pages: int     # 회사를 말하지 않은 말 하나에 DART에서 받는 쪽 수의 상한 (한 쪽이 요청 한 번, 100건)

    def __post_init__(self) -> None:
        def number(name: str, low: float, high: float) -> None:
            _require_number(self, "helper", name, low, high, whole=True)

        number("prompt_version", 1, 999)
        number("max_output_tokens", 50, 2000)
        number("max_tool_calls", 1, 5)
        number("rows_shown", 1, 100)
        number("max_news_requests", 1, _NAVER_DAILY_LIMIT)
        number("max_filing_requests", 1, _DART_DAILY_LIMIT)
        number("max_filing_pages", 1, 100)


@dataclass(frozen=True, slots=True)
class MarketIndexSettings:
    """지수(코스피, 코스닥)의 하루 값을 받을 때 쓰는 값 (docs/design.md 28번). 받은 값은 저장하지 않는다."""
    min_interval_seconds: float
    timeout_seconds: float
    attempts: int
    names: tuple[str, ...]    # 볼 수 있는 지수의 이름. 자료의 지수 이름과 글자가 같아야 한다
    max_requests: int         # 프로그램을 한 번 띄운 동안 보낼 수 있는 요청 수의 상한

    def __post_init__(self) -> None:
        def number(name: str, low: float, high: float, whole: bool) -> None:
            _require_number(self, "market_index", name, low, high, whole=whole)

        number("min_interval_seconds", 0.5, 3600, whole=False)
        number("timeout_seconds", 1, 600, whole=False)
        number("attempts", 1, 10, whole=True)
        number("max_requests", 1, 1000, whole=True)
        names = self.names
        if not names or len(set(names)) != len(names) or not all(name.strip() == name and name for name in names):
            raise InvalidSettings(
                f"market_index.names는 비어 있지 않은 이름을 겹치지 않게 적습니다: {names!r}")


@dataclass(frozen=True, slots=True)
class Settings:
    config_dir: Path
    data_dir: Path
    dart: DartSettings
    naver: NaverSettings
    llm: LlmSettings
    theme: ThemeSettings
    tags: TagSettings
    helper: HelperSettings
    market_index: MarketIndexSettings

    @property
    def repo_dir(self) -> Path:
        return self.config_dir.parent

    @property
    def confirm_llm(self) -> LlmSettings:
        """확인하는 모델에 물을 때 쓰는 값. 모델만 다르고 나머지는 [llm]과 같다."""
        return replace(self.llm, model=self.theme.confirm_model)

    @property
    def categories_file(self) -> Path:
        return self.config_dir / "categories.toml"

    @property
    def explanations_file(self) -> Path:
        """쉬운 설명 사전: 범주마다 주식을 모르는 사람이 읽을 설명."""
        return self.config_dir / "explanations.toml"

    @property
    def split_file(self) -> Path:
        return self.config_dir / "split.toml"

    @property
    def stocks_file(self) -> Path:
        """뉴스를 받을 종목 목록."""
        return self.config_dir / "stocks.toml"

    @property
    def tags_file(self) -> Path:
        """뉴스 제목에 붙이는 태그의 목록 (상위 태그와 세부 태그)."""
        return self.config_dir / "tags.toml"

    @property
    def tag_prompt_file(self) -> Path:
        """태그 붙이기 프롬프트. 판 번호가 파일 이름에 들어 있다."""
        return self.config_dir / "prompts" / f"tag_p{self.tags.prompt_version}.toml"

    @property
    def chat_words_file(self) -> Path:
        """대화가 사람의 말에서 조건을 알아들을 때 쓰는 낱말."""
        return self.config_dir / "chat_words.toml"

    def tag_answers_file(self, number: int) -> Path:
        """실제 뉴스 제목에 태그 정답을 매겨 둔 것 가운데 그 번호의 벌."""
        return self.config_dir / f"tag_answers_{number}.toml"

    @property
    def helper_prompt_file(self) -> Path:
        """설정에 적힌 판의 도구 고르기 프롬프트 파일."""
        return self.config_dir / "prompts" / f"helper_p{self.helper.prompt_version}.toml"

    @property
    def helper_advice_words_file(self) -> Path:
        """조언을 묻는 말을 알아보는 문구. 이 문구가 든 말은 모델에 묻지 않고 막는다."""
        return self.config_dir / "helper_advice_words.toml"

    def helper_traps_file(self, number: int) -> Path:
        """도구 고르기를 재는 함정(답을 아는 지어낸 말) 가운데 그 번호의 벌. 1벌의 파일 이름에는 번호가 없다."""
        return self.config_dir / ("helper_traps.toml" if number == 1 else f"helper_traps_{number}.toml")

    @property
    def news_traps_file(self) -> Path:
        """뉴스 정제를 재는 함정 자료 (답을 아는 지어낸 제목)."""
        return self.config_dir / "news_traps.toml"

    @property
    def rules_file(self) -> Path:
        return self.config_dir / "label_rules.toml"

    @property
    def prompt_file(self) -> Path:
        """설정에 적힌 판의 라벨 프롬프트 파일."""
        return self.config_dir / "prompts" / f"label_p{self.llm.prompt_version}.toml"

    @property
    def theme_bucket_prompt_file(self) -> Path:
        """설정에 적힌 판의 테마 칸 고르기 프롬프트 파일."""
        return self.config_dir / "prompts" / f"theme_bucket_p{self.theme.bucket_prompt_version}.toml"

    @property
    def theme_yes_no_prompt_file(self) -> Path:
        """설정에 적힌 판의 테마 예/아니오 프롬프트 파일."""
        return self.config_dir / "prompts" / f"theme_yes_no_p{self.theme.yes_no_prompt_version}.toml"

    def theme_traps_file(self, number: int) -> Path:
        """테마 가르기를 재는 테마 함정 가운데 그 번호의 벌 (1 = 첫째 함정, 2 = 둘째 함정)."""
        return self.config_dir / f"theme_traps_{number}.toml"

    def real_title_traps_file(self, number: int) -> Path:
        """실제 뉴스 제목에 정답 칸을 매겨 둔 실제 제목 함정 가운데 그 번호의 벌."""
        return self.config_dir / f"real_title_traps_{number}.toml"

    @property
    def results_dir(self) -> Path:
        """잰 숫자를 적어 저장소에 올리는 폴더. 받은 원본은 여기에 두지 않는다."""
        return self.repo_dir / "results"

    @property
    def demo_filings_file(self) -> Path:
        return self.config_dir / "demo_filings.toml"

    def for_demo(self) -> "Settings":
        """견본 자료용 설정. 자료 폴더만 다르므로 견본과 실제 자료가 섞이지 않는다."""
        return replace(self, data_dir=self.data_dir / DEMO_DATA_FOLDER)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def db_file(self) -> Path:
        return self.data_dir / "kmec.db"

    @property
    def corp_codes_file(self) -> Path:
        """DART에서 받은 회사 고유번호 파일 (압축 파일 그대로). 공시를 새로 받아 찾을 때 회사를 찾는 데 쓴다."""
        return self.data_dir / "dart_corp_codes.zip"

    @property
    def env_file(self) -> Path:
        return self.repo_dir / ".env"


def find_config_dir(env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Path:
    """설정 폴더. 환경 변수 KMEC_CONFIG_DIR, 없으면 실행한 폴더의 configs/."""
    # os.environ을 인자 이름(env)에 다시 담지 않는다. 시험이 여기서 실패하면 시험 도구가
    # 인자의 값을 출력에 찍는데, 그때 환경 변수 전체가 찍히는 것을 막기 위해서다.
    chosen = (os.environ if env is None else env).get(CONFIG_DIR_ENV)
    path = Path(chosen) if chosen else (cwd or Path.cwd()) / "configs"
    if not (path / "base.toml").is_file():
        raise InvalidSettings(
            f"설정 폴더에 base.toml이 없습니다: {path} "
            f"(저장소 폴더에서 실행하거나 {CONFIG_DIR_ENV}를 지정하세요)"
        )
    return path.resolve()


def _read(path: Path) -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def _merge_local(merged: dict, local: dict) -> None:
    for table, values in local.items():
        if table not in merged:
            raise InvalidSettings(f"local.toml에 base.toml에 없는 표가 있습니다: [{table}]")
        if not isinstance(values, dict) or not isinstance(merged[table], dict):
            raise InvalidSettings(f"local.toml의 [{table}]은 표여야 합니다")
        unknown = set(values) - set(merged[table])
        if unknown:
            raise InvalidSettings(
                f"local.toml의 [{table}]에 base.toml에 없는 항목이 있습니다: {sorted(unknown)}"
            )
        merged[table] = {**merged[table], **values}


def _require_exact_names(table: object, settings_class: type, table_name: str) -> dict:
    """표에 그 설정의 항목이 빠짐없이, 모르는 항목 없이 들어 있는지 본다."""
    names = settings_class.__dataclass_fields__.keys()
    if not isinstance(table, dict) or set(table) != set(names):
        found = sorted(table) if isinstance(table, dict) else table
        raise InvalidSettings(f"[{table_name}]에는 {sorted(names)}가 있어야 합니다: {found!r}")
    return table


def _llm_settings(table: object) -> LlmSettings:
    return LlmSettings(**_require_exact_names(table, LlmSettings, "llm"))


def _theme_settings(table: object) -> ThemeSettings:
    return ThemeSettings(**_require_exact_names(table, ThemeSettings, "theme"))


def _tag_settings(table: object) -> TagSettings:
    return TagSettings(**_require_exact_names(table, TagSettings, "tags"))


def _helper_settings(table: object) -> HelperSettings:
    return HelperSettings(**_require_exact_names(table, HelperSettings, "helper"))


def _market_index_settings(table: object) -> MarketIndexSettings:
    table = _require_exact_names(table, MarketIndexSettings, "market_index")
    names = table["names"]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise InvalidSettings(f"market_index.names는 글자의 목록이어야 합니다: {names!r}")
    return MarketIndexSettings(**{**table, "names": tuple(names)})


def _naver_settings(table: object) -> NaverSettings:
    return NaverSettings(**_require_exact_names(table, NaverSettings, "naver"))


def _dart_settings(table: object) -> DartSettings:
    table = _require_exact_names(table, DartSettings, "dart")
    classes = table["corp_classes"]
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise InvalidSettings(f"dart.corp_classes는 글자의 목록이어야 합니다: {classes!r}")
    return DartSettings(**{**table, "corp_classes": tuple(classes)})


def load_settings(config_dir: Path) -> Settings:
    config_dir = Path(config_dir).resolve()
    merged = _read(config_dir / "base.toml")
    local_file = config_dir / "local.toml"
    if local_file.is_file():
        _merge_local(merged, _read(local_file))
    unknown = set(merged) - {"paths", "dart", "naver", "llm", "theme", "tags", "helper", "market_index"}
    if unknown:
        raise InvalidSettings(f"모르는 표가 있습니다: {sorted(unknown)}")
    try:
        data_dir = merged["paths"]["data_dir"]
        dart_table = merged["dart"]
        naver_table = merged["naver"]
        llm_table = merged["llm"]
        theme_table = merged["theme"]
        tags_table = merged["tags"]
        helper_table = merged["helper"]
        market_index_table = merged["market_index"]
    except (KeyError, TypeError) as error:
        raise InvalidSettings(f"설정에 빠진 항목이 있습니다: {error}") from None
    if not isinstance(data_dir, str) or not data_dir.strip():
        raise InvalidSettings("paths.data_dir는 비어 있지 않은 글자여야 합니다")
    # 상대 경로는 저장소 폴더(설정 폴더의 위) 기준이다.
    data_path = Path(data_dir).expanduser()
    if not data_path.is_absolute():
        data_path = config_dir.parent / data_path
    return Settings(config_dir=config_dir, data_dir=data_path.resolve(),
                    dart=_dart_settings(dart_table), naver=_naver_settings(naver_table),
                    llm=_llm_settings(llm_table), theme=_theme_settings(theme_table),
                    tags=_tag_settings(tags_table), helper=_helper_settings(helper_table),
                    market_index=_market_index_settings(market_index_table))


# ── 비밀 값 ───────────────────────────────────────────────────────────────────

def read_env_file(path: Path) -> dict[str, str]:
    """`.env` 파일의 `이름=값` 줄을 읽는다. 없는 파일이면 빈 묶음."""
    path = Path(path)
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[name.strip()] = value
    return values


def secret(name: str, env: Mapping[str, str] | None = None, env_file: Path | None = None) -> str:
    """비밀 값 하나. 환경 변수가 먼저이고, 없으면 .env 파일에서 찾는다."""
    # os.environ을 인자 이름(env)에 다시 담지 않는다 (find_config_dir의 설명과 같은 이유).
    value = (os.environ if env is None else env).get(name)
    if not value and env_file is not None:
        value = read_env_file(env_file).get(name)
    if not value or not value.strip():
        raise MissingSecret(
            f"{name}이 없습니다. 환경 변수로 주거나 .env 파일에 적어 주세요 (.env.example 참고)."
        )
    return value.strip()
