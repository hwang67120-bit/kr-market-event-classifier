"""사건 범주 목록. configs/categories.toml 한 곳에서만 읽는다 (docs/design.md 3번)."""
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

_KEY = re.compile(r"[a-z][a-z0-9_]*")

# 범주 키로 쓸 수 없는 이름. 모델의 답을 읽지 못했을 때 라벨 자리에 쓴다.
PARSE_FAIL = "parse_fail"
PARSE_FAIL_NAME = "답을 읽지 못함"   # 그 자리를 사람에게 보여 줄 때의 이름


class InvalidCategories(ValueError):
    """범주 설정이 규칙에 맞지 않는다."""


class UnknownCategory(KeyError):
    """목록에 없는 범주 키."""


class NotACategory(ValueError):
    """사람이 적은 것이 범주 키도 범주 이름도 아니다."""


@dataclass(frozen=True, slots=True)
class Category:
    key: str
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class CategorySet:
    version: int
    fallback: str
    categories: tuple[Category, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.version, int) or isinstance(self.version, bool) or self.version < 1:
            raise InvalidCategories(f"version은 1 이상의 정수여야 합니다: {self.version!r}")
        if len(self.categories) < 2:
            raise InvalidCategories("범주는 둘 이상이어야 합니다")
        keys = [c.key for c in self.categories]
        names = [c.name for c in self.categories]
        for category in self.categories:
            if not isinstance(category.key, str) or not _KEY.fullmatch(category.key):
                raise InvalidCategories(
                    f"범주 키는 영문 소문자로 시작하고 소문자·숫자·밑줄만 씁니다: {category.key!r}"
                )
            if category.key == PARSE_FAIL:
                raise InvalidCategories(f"'{PARSE_FAIL}'은 범주 키로 쓸 수 없습니다")
            if not isinstance(category.name, str) or not category.name.strip():
                raise InvalidCategories(f"범주 이름이 비어 있습니다: {category.key}")
            if not isinstance(category.description, str) or not category.description.strip():
                raise InvalidCategories(f"범주 설명이 비어 있습니다: {category.key}")
        if len(set(keys)) != len(keys):
            raise InvalidCategories(f"범주 키가 겹칩니다: {sorted(keys)}")
        if len(set(names)) != len(names):
            raise InvalidCategories(f"범주 이름이 겹칩니다: {sorted(names)}")
        if self.fallback not in keys:
            raise InvalidCategories(f"fallback이 범주 목록에 없습니다: {self.fallback!r}")

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(c.key for c in self.categories)

    def __contains__(self, key: object) -> bool:
        return key in self.keys

    def get(self, key: str) -> Category:
        for category in self.categories:
            if category.key == key:
                return category
        raise UnknownCategory(key)


def category_key_of(written: str, categories: CategorySet) -> str:
    """범주 키나 범주 이름으로 적은 것을 범주 키로 바꾼다. 글자 전체가 같아야 한다. 둘 다 아니면 NotACategory."""
    for category in categories.categories:
        if written in (category.key, category.name):
            return category.key
    names = ", ".join(f"{category.name}({category.key})" for category in categories.categories)
    raise NotACategory(f"범주 목록에 없습니다: {written!r}. 쓸 수 있는 것: {names}")


def load_categories(path: Path) -> CategorySet:
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    unknown = set(raw) - {"version", "fallback", "category"}
    if unknown:
        raise InvalidCategories(f"모르는 항목이 있습니다: {sorted(unknown)}")
    entries = raw.get("category", [])
    if not isinstance(entries, list):
        raise InvalidCategories("범주는 [[category]] 꼴로 적습니다")
    categories = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise InvalidCategories("범주는 [[category]] 꼴로 적습니다")
        missing = {"key", "name", "description"} - set(entry)
        extra = set(entry) - {"key", "name", "description"}
        if missing or extra:
            raise InvalidCategories(
                f"범주 항목이 맞지 않습니다 (빠짐: {sorted(missing)}, 남음: {sorted(extra)}): {entry}"
            )
        categories.append(Category(entry["key"], entry["name"], entry["description"]))
    if "version" not in raw or "fallback" not in raw:
        raise InvalidCategories("version과 fallback이 있어야 합니다")
    return CategorySet(raw["version"], raw["fallback"], tuple(categories))
