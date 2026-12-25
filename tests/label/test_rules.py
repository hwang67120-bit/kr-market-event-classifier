import pytest

from kmec.domain.categories import Category, CategorySet
from kmec.domain.label import Label
from kmec.label.rules import InvalidRules, RuleMatch, load_rules, remove_spaces

# 시험용으로 지어낸 작은 범주 목록과 규칙이다.
CATEGORIES = CategorySet(version=3, fallback="other", categories=(
    Category("legal", "소송", "소송"),
    Category("financing", "증자", "증자"),
    Category("other", "기타", "나머지"),
))

RULES = """
version = 2
category_version = 3

[[rule]]
category = "legal"
keywords = ["소송"]

[[rule]]
category = "financing"
keywords = ["유상증자", "전환사채"]
"""


def write_rules(tmp_path, text=RULES):
    path = tmp_path / "label_rules.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def rules(tmp_path):
    return load_rules(write_rules(tmp_path), CATEGORIES)


def test_rules_are_read(rules):
    assert (rules.version, rules.category_version, rules.fallback) == (2, 3, "other")
    assert [(rule.category, rule.keywords) for rule in rules.rules] == [
        ("legal", ("소송",)), ("financing", ("유상증자", "전환사채"))]


def test_the_labeler_name_carries_the_rules_version(rules):
    assert rules.labeler == "rule:v2"


def test_a_title_gets_the_category_of_the_keyword_it_contains(rules):
    assert rules.match("주요사항보고서(유상증자결정)") == RuleMatch("financing", "유상증자")
    assert rules.match("주요사항보고서(전환사채권발행결정)") == RuleMatch("financing", "전환사채")


def test_a_title_no_rule_catches_goes_to_the_fallback(rules):
    assert rules.match("사업보고서") == RuleMatch("other", None)
    assert rules.match("") == RuleMatch("other", None)


def test_the_first_rule_wins_when_two_could_match(rules):
    """소송 규칙이 위에 있으므로, 증자를 다투는 소송은 소송이다."""
    assert rules.match("소송등의제기(유상증자 무효)") == RuleMatch("legal", "소송")


def test_spaces_in_the_title_do_not_matter(rules):
    assert remove_spaces(" 유상 증자\t결정\n") == "유상증자결정"
    assert rules.match("주요사항보고서 (유상 증자 결정)").category == "financing"


def test_a_correction_mark_does_not_hide_the_keyword(rules):
    assert rules.match("[기재정정]주요사항보고서(유상증자결정)").category == "financing"


# ── 잘못 적은 규칙 파일 ───────────────────────────────────────────────────────

def test_rules_written_for_another_category_version_are_refused(tmp_path):
    path = write_rules(tmp_path, RULES.replace("category_version = 3", "category_version = 2"))
    with pytest.raises(InvalidRules, match="범주 2판"):
        load_rules(path, CATEGORIES)


@pytest.mark.parametrize("old, new", [
    ('category = "legal"', 'category = "lawsuit"'),                 # 범주 목록에 없음
    ('category = "legal"', 'category = "other"'),                   # fallback에는 규칙을 두지 않음
    ('keywords = ["소송"]', "keywords = []"),                        # 낱말이 없음
    ('keywords = ["소송"]', 'keywords = "소송"'),                    # 목록이 아님
    ('keywords = ["소송"]', 'keywords = [""]'),                      # 빈 낱말은 모든 제목에 걸린다
    ('keywords = ["소송"]', 'keywords = ["소송 제기"]'),             # 낱말에 공백
    ('keywords = ["소송"]', "keywords = [3]"),
    ('keywords = ["소송"]', 'keywords = ["소송", "유상증자"]'),      # 두 규칙에 같은 낱말
    ('keywords = ["소송"]', 'keywords = ["소송", "소송"]'),          # 한 규칙에 같은 낱말
    ('keywords = ["소송"]', 'keywords = ["소송"]\nnote = "x"'),      # 모르는 항목
    ("version = 2", "version = 0"),
    ("version = 2", 'version = "2"'),
    ("version = 2\n", ""),                                          # version 없음
    ("category_version = 3\n", ""),
    ("version = 2", "version = 2\nauthor = 1"),                     # 맨 위에 모르는 항목
])
def test_a_badly_written_rules_file_is_refused(tmp_path, old, new):
    assert old in RULES
    with pytest.raises(InvalidRules):
        load_rules(write_rules(tmp_path, RULES.replace(old, new, 1)), CATEGORIES)


def test_a_file_without_rules_is_refused(tmp_path):
    with pytest.raises(InvalidRules):
        load_rules(write_rules(tmp_path, "version = 1\ncategory_version = 3\n"), CATEGORIES)
    with pytest.raises(InvalidRules):
        load_rules(write_rules(tmp_path, 'version = 1\ncategory_version = 3\nrule = "x"\n'), CATEGORIES)


# ── 제목 하나의 라벨 ──────────────────────────────────────────────────────────

def test_a_title_gets_a_label_with_the_matched_keyword_as_its_evidence(rules):
    assert rules.label_title("dart:1", "제3자배정 유상증자 결정") == Label("dart:1", "rule:v2", "financing", 3, "유상증자")
    assert rules.label_title("typed", "손해배상청구 소송 제기") == Label("typed", "rule:v2", "legal", 3, "소송")


def test_a_title_without_any_keyword_gets_the_fallback_and_no_evidence(rules):
    assert rules.label_title("dart:2", "기업설명회 개최") == Label("dart:2", "rule:v2", "other", 3, None)


def test_the_label_of_a_title_is_what_match_finds(rules):
    for title in ["전환사채 발행 뒤 소송", "유 상 증 자", "아무 낱말도 없음"]:
        match, made = rules.match(title), rules.label_title("dart:3", title)
        assert (made.category, made.evidence) == (match.category, match.keyword)
