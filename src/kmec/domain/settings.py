"""설정 읽기. 경로와 설정값은 configs/ 에서만 정한다 (docs/design.md 12번).

읽는 순서: configs/base.toml -> configs/local.toml (있으면 같은 이름의 값을 덮어씀).
비밀 값(인증키)은 설정 파일에 두지 않고 환경 변수나 .env 파일에서만 읽는다.
"""
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

CONFIG_DIR_ENV = "KMEC_CONFIG_DIR"
DEMO_DATA_FOLDER = "demo"   # 견본 자료는 자료 폴더 안의 이 폴더에 따로 둔다

# DART가 정한 값 (개발가이드 '공시검색', 2026-12-16 확인)
_DART_CORP_CLASSES = {"Y", "K", "N", "E"}
_DART_MAX_PAGE_COUNT = 100
_DART_DAILY_LIMIT = 20000


class InvalidSettings(ValueError):
    """설정 파일이 규칙에 맞지 않는다."""


class MissingSecret(RuntimeError):
    """필요한 비밀 값이 없다. 오류 글에는 이름만 적고 값은 적지 않는다."""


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
            value = getattr(self, name)
            kinds = (int,) if whole else (int, float)
            if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
                raise InvalidSettings(f"dart.{name}은 {low}~{high} 사이의 숫자여야 합니다: {value!r}")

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
class Settings:
    config_dir: Path
    data_dir: Path
    dart: DartSettings

    @property
    def repo_dir(self) -> Path:
        return self.config_dir.parent

    @property
    def categories_file(self) -> Path:
        return self.config_dir / "categories.toml"

    @property
    def split_file(self) -> Path:
        return self.config_dir / "split.toml"

    @property
    def rules_file(self) -> Path:
        return self.config_dir / "label_rules.toml"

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


def _dart_settings(table: object) -> DartSettings:
    names = DartSettings.__dataclass_fields__.keys()
    if not isinstance(table, dict) or set(table) != set(names):
        found = sorted(table) if isinstance(table, dict) else table
        raise InvalidSettings(f"[dart]에는 {sorted(names)}가 있어야 합니다: {found!r}")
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
    unknown = set(merged) - {"paths", "dart"}
    if unknown:
        raise InvalidSettings(f"모르는 표가 있습니다: {sorted(unknown)}")
    try:
        data_dir = merged["paths"]["data_dir"]
        dart_table = merged["dart"]
    except (KeyError, TypeError) as error:
        raise InvalidSettings(f"설정에 빠진 항목이 있습니다: {error}") from None
    if not isinstance(data_dir, str) or not data_dir.strip():
        raise InvalidSettings("paths.data_dir는 비어 있지 않은 글자여야 합니다")
    # 상대 경로는 저장소 폴더(설정 폴더의 위) 기준이다.
    data_path = Path(data_dir).expanduser()
    if not data_path.is_absolute():
        data_path = config_dir.parent / data_path
    return Settings(config_dir=config_dir, data_dir=data_path.resolve(),
                    dart=_dart_settings(dart_table))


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
