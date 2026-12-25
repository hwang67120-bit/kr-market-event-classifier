"""규칙 라벨: 공시 제목에 든 낱말로 범주를 정한다 (docs/design.md 6번).

규칙은 configs/label_rules.toml 에 적는다. 위에서부터 차례로 보고, 낱말이 처음 걸린 규칙의 범주를 붙인다.
아무 규칙에도 걸리지 않으면 범주 목록의 fallback(기타)을 붙인다.

제목과 낱말은 공백을 모두 뗀 뒤 견준다. "유상 증자"와 "유상증자"를 같게 보기 위해서다.
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

from kmec.domain.categories import CategorySet
from kmec.domain.label import Label


RULE_LABELER_PREFIX = "rule:"   # 규칙이 붙인 라벨의 라벨러 이름은 이렇게 시작한다


class InvalidRules(ValueError):
    """규칙 파일이 맞지 않는다."""


@dataclass(frozen=True, slots=True)
class Rule:
    category: str
    keywords: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RuleMatch:
    category: str
    keyword: str | None   # 걸린 낱말. 아무 규칙에도 걸리지 않았으면 None


@dataclass(frozen=True, slots=True)
class RuleSet:
    version: int
    category_version: int
    fallback: str
    rules: tuple[Rule, ...]

    @property
    def labeler(self) -> str:
        """이 규칙으로 붙인 라벨의 라벨러 이름. 규칙을 고쳐 version을 올리면 이름도 바뀐다."""
        return f"{RULE_LABELER_PREFIX}v{self.version}"

    def match(self, title: str) -> RuleMatch:
        squeezed = remove_spaces(title)
        for rule in self.rules:
            for keyword in rule.keywords:
                if keyword in squeezed:
                    return RuleMatch(rule.category, keyword)
        return RuleMatch(self.fallback, None)

    def label_title(self, doc_id: str, title: str) -> Label:
        """제목 하나에 붙는 규칙 라벨. 근거 자리에는 걸린 낱말을 적는다."""
        match = self.match(title)
        return Label(doc_id, self.labeler, match.category, self.category_version, evidence=match.keyword)


def remove_spaces(text: str) -> str:
    return "".join(text.split())


def _positive_int(raw: dict, name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise InvalidRules(f"{name}은 1 이상의 정수여야 합니다: {value!r}")
    return value


def _read_keywords(entry: dict) -> tuple[str, ...]:
    keywords = entry["keywords"]
    if not isinstance(keywords, list) or not keywords:
        raise InvalidRules(f"keywords는 비어 있지 않은 목록이어야 합니다: {entry['category']}")
    for keyword in keywords:
        if not isinstance(keyword, str) or not keyword or keyword != remove_spaces(keyword):
            raise InvalidRules(f"낱말은 공백 없는 글자여야 합니다: {keyword!r} ({entry['category']})")
    return tuple(keywords)


def _read_rule(entry: object, categories: CategorySet) -> Rule:
    if not isinstance(entry, dict) or set(entry) != {"category", "keywords"}:
        raise InvalidRules(f"규칙에는 category와 keywords만 적습니다: {entry!r}")
    category = entry["category"]
    if category not in categories:
        raise InvalidRules(f"범주 목록에 없는 범주입니다: {category!r}")
    if category == categories.fallback:
        raise InvalidRules(f"'{category}'은 아무 규칙에도 걸리지 않을 때 붙는 범주라 규칙을 두지 않습니다")
    return Rule(category, _read_keywords(entry))


def _reject_repeated_keywords(rules: list[Rule]) -> None:
    seen: dict[str, str] = {}
    for rule in rules:
        for keyword in rule.keywords:
            if keyword in seen:
                raise InvalidRules(
                    f"낱말 {keyword!r}이 두 번 나옵니다 ({seen[keyword]}, {rule.category})"
                )
            seen[keyword] = rule.category


def load_rules(path: Path, categories: CategorySet) -> RuleSet:
    """규칙 파일을 읽는다. 범주 목록과 판 번호가 맞지 않으면 오류를 낸다."""
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    unknown = set(raw) - {"version", "category_version", "rule"}
    if unknown:
        raise InvalidRules(f"모르는 항목이 있습니다: {sorted(unknown)}")
    version = _positive_int(raw, "version")
    category_version = _positive_int(raw, "category_version")
    if category_version != categories.version:
        raise InvalidRules(
            f"이 규칙은 범주 {category_version}판에 맞춰 쓴 것인데 지금 범주는 {categories.version}판입니다. "
            "규칙을 새 범주에 맞게 고친 뒤 version과 category_version을 올리세요."
        )
    entries = raw.get("rule")
    if not isinstance(entries, list) or not entries:
        raise InvalidRules("규칙은 [[rule]] 꼴로 하나 이상 적습니다")
    rules = [_read_rule(entry, categories) for entry in entries]
    _reject_repeated_keywords(rules)
    return RuleSet(version, category_version, categories.fallback, tuple(rules))
