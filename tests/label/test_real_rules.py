"""저장소에 실제로 들어 있는 규칙 파일(configs/label_rules.toml)을 본다.

아래 제목은 공시 보고서 이름의 꼴을 흉내 내어 지어낸 것이다. 실제 공시 목록에서 옮긴 것이 아니다.
실제 공시를 받은 뒤에는 그 제목으로 바꾼다.
"""
from pathlib import Path

import pytest

from kmec.domain.categories import load_categories
from kmec.domain.settings import load_settings
from kmec.label.rules import load_rules

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture(scope="module")
def categories():
    return load_categories(load_settings(CONFIGS).categories_file)


@pytest.fixture(scope="module")
def rules(categories):
    return load_rules(load_settings(CONFIGS).rules_file, categories)


def test_real_rules_load_and_match_the_real_categories(rules, categories):
    assert rules.category_version == categories.version
    assert rules.labeler == f"rule:v{rules.version}"


def test_every_category_except_the_fallback_has_a_rule(rules, categories):
    with_rules = {rule.category for rule in rules.rules}
    assert with_rules == set(categories.keys) - {categories.fallback}


@pytest.mark.parametrize("title, category", [
    ("주요사항보고서(유상증자결정)", "financing"),
    ("[기재정정]주요사항보고서(유상증자결정)", "financing"),
    ("주요사항보고서(전환사채권발행결정)", "financing"),
    ("주요사항보고서(감자결정)", "financing"),
    ("주식분할결정", "financing"),                       # 회사 분할이 아니다
    ("단일판매ㆍ공급계약체결", "contract"),
    ("단일판매ㆍ공급계약해지", "contract"),
    ("영업(잠정)실적(공정공시)", "earnings"),
    ("연결재무제표기준영업(잠정)실적(공정공시)", "earnings"),
    ("매출액또는손익구조30%(대규모법인은15%)이상변동", "earnings"),
    ("소송등의제기ㆍ신청(일정금액이상의청구)", "legal"),
    ("횡령ㆍ배임혐의발생", "legal"),
    ("주요사항보고서(회사합병결정)", "mna"),
    ("주요사항보고서(회사분할결정)", "mna"),
    ("타법인주식및출자증권취득결정", "mna"),
    ("현금ㆍ현물배당결정", "shareholder_return"),
    ("주요사항보고서(자기주식취득결정)", "shareholder_return"),
    ("주식소각결정", "shareholder_return"),
    ("주식등의대량보유상황보고서(일반)", "ownership"),
    ("임원ㆍ주요주주특정증권등소유상황보고서", "ownership"),   # 경영진 변경이 아니다
    ("최대주주변경", "ownership"),
    ("대표이사변경", "management"),
    ("사외이사의선임ㆍ해임또는중도퇴임에관한신고", "management"),
    ("사업보고서", "other"),                             # 정기 보고서는 기타
    ("분기보고서", "other"),
    ("기업설명회(IR)개최", "other"),
])
def test_sample_titles_get_the_expected_category(rules, title, category):
    assert rules.match(title).category == category


@pytest.mark.parametrize("title, category", [
    ("소송등의제기ㆍ신청(합병무효)", "legal"),            # 합병이라는 낱말이 있어도 소송이다
    ("소송등의제기ㆍ신청(신주발행금지, 유상증자)", "legal"),
    ("주요사항보고서(교환사채권발행결정) 자기주식 대상", "financing"),   # 자금 조달이 먼저
])
def test_order_decides_when_two_rules_could_match(rules, title, category):
    assert rules.match(title).category == category
