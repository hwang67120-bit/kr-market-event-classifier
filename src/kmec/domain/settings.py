"""설정 읽기. 경로와 설정값은 configs/ 에서만 정한다 (docs/design.md 12번).

읽는 순서: configs/base.toml -> configs/local.toml (있으면 같은 이름의 값을 덮어씀).
"""
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR_ENV = "KMEC_CONFIG_DIR"


class InvalidSettings(ValueError):
    """설정 파일이 규칙에 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Settings:
    config_dir: Path
    data_dir: Path

    @property
    def categories_file(self) -> Path:
        return self.config_dir / "categories.toml"

    @property
    def split_file(self) -> Path:
        return self.config_dir / "split.toml"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def db_file(self) -> Path:
        return self.data_dir / "kmec.db"


def find_config_dir(env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Path:
    """설정 폴더. 환경 변수 KMEC_CONFIG_DIR, 없으면 실행한 폴더의 configs/."""
    env = os.environ if env is None else env
    chosen = env.get(CONFIG_DIR_ENV)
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


def load_settings(config_dir: Path) -> Settings:
    config_dir = Path(config_dir).resolve()
    merged = _read(config_dir / "base.toml")
    local_file = config_dir / "local.toml"
    if local_file.is_file():
        for table, values in _read(local_file).items():
            if table not in merged:
                raise InvalidSettings(f"local.toml에 base.toml에 없는 표가 있습니다: [{table}]")
            if not isinstance(values, dict):
                raise InvalidSettings(f"local.toml의 [{table}]은 표여야 합니다")
            unknown = set(values) - set(merged[table])
            if unknown:
                raise InvalidSettings(
                    f"local.toml의 [{table}]에 base.toml에 없는 항목이 있습니다: {sorted(unknown)}"
                )
            merged[table] = {**merged[table], **values}
    try:
        data_dir = merged["paths"]["data_dir"]
    except KeyError as error:
        raise InvalidSettings(f"설정에 빠진 항목이 있습니다: {error}") from None
    if not isinstance(data_dir, str) or not data_dir.strip():
        raise InvalidSettings("paths.data_dir는 비어 있지 않은 글자여야 합니다")
    # 상대 경로는 저장소 폴더(설정 폴더의 위) 기준이다.
    data_path = Path(data_dir).expanduser()
    if not data_path.is_absolute():
        data_path = config_dir.parent / data_path
    return Settings(config_dir=config_dir, data_dir=data_path.resolve())
