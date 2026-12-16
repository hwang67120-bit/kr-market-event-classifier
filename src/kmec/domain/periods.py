"""날짜를 학습·개발·평가 기간으로 나눈다 (docs/design.md 5번).

    오래됨 ─────────────────────────────────── 최근
    [   학습 기간   ][ 개발 기간 ][   평가 기간   ]
                    ^ dev_start  ^ eval_start

문서의 날짜만으로 정한다. 경계 날짜는 그날부터 뒤쪽 기간에 든다.
"""
import tomllib
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path


class Period(StrEnum):
    TRAIN = "train"
    DEV = "dev"
    EVAL = "eval"


class PeriodsNotSet(RuntimeError):
    """경계 날짜를 아직 정하지 않았다."""


class InvalidPeriods(ValueError):
    """경계 날짜가 규칙에 맞지 않는다."""


def _require_date(name: str, value: object) -> None:
    # datetime은 date의 하위 형식이라 따로 막는다.
    if not isinstance(value, date) or isinstance(value, datetime):
        raise InvalidPeriods(f"{name}은 날짜여야 합니다 (따옴표 없이 2026-01-31 꼴): {value!r}")


@dataclass(frozen=True, slots=True)
class Periods:
    dev_start: date
    eval_start: date

    def __post_init__(self) -> None:
        _require_date("dev_start", self.dev_start)
        _require_date("eval_start", self.eval_start)
        if not self.dev_start < self.eval_start:
            raise InvalidPeriods(
                f"dev_start({self.dev_start})는 eval_start({self.eval_start})보다 앞이어야 합니다"
            )

    def period_of(self, day: date) -> Period:
        _require_date("날짜", day)
        if day < self.dev_start:
            return Period.TRAIN
        if day < self.eval_start:
            return Period.DEV
        return Period.EVAL


def load_periods(path: Path) -> Periods:
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    unknown = set(raw) - {"dev_start", "eval_start"}
    if unknown:
        raise InvalidPeriods(f"모르는 항목이 있습니다: {sorted(unknown)}")
    if not raw:
        raise PeriodsNotSet(f"기간 경계를 아직 정하지 않았습니다: {path}")
    missing = {"dev_start", "eval_start"} - set(raw)
    if missing:
        raise InvalidPeriods(f"경계 날짜는 둘 다 있어야 합니다. 빠진 것: {sorted(missing)}")
    return Periods(raw["dev_start"], raw["eval_start"])
