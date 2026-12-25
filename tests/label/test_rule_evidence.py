"""규칙 라벨의 분류 근거: 저장된 라벨과 제목으로, 없는 것을 지어내지 않고 까닭을 적는지."""
import pytest

from kmec.domain.categories import Category, CategorySet, UnknownCategory
from kmec.domain.evidence import Evidence
from kmec.domain.label import Label
from kmec.label.rule_evidence import rule_evidence

# 시험용으로 지어낸 작은 범주 목록이다.
CATEGORIES = CategorySet(version=3, fallback="other", categories=(
    Category("legal", "소송·제재", "소송"),
    Category("financing", "증자·감자·사채", "증자"),
    Category("other", "기타", "나머지"),
))


def rule_label(category: str, keyword: str | None, labeler: str = "rule:v2") -> Label:
    return Label("dart:20260102000001", labeler, category, 3, evidence=keyword)


def test_a_keyword_in_the_title_is_the_term_the_phrase_and_the_reason():
    evidence = rule_evidence("주요사항보고서(유상증자결정)", rule_label("financing", "유상증자"), CATEGORIES)
    assert evidence == Evidence(
        "제목에 있는 낱말 \"유상증자\" 때문에 '증자·감자·사채' 범주로 분류했습니다.",
        terms=("유상증자",), phrases=("유상증자",))


def test_the_phrase_is_written_as_the_title_writes_it():
    title = "주요사항보고서 (유상 증자 결정)"
    evidence = rule_evidence(title, rule_label("financing", "유상증자"), CATEGORIES)
    assert evidence.terms == ("유상증자",)       # 규칙 파일에 적힌 그대로
    assert evidence.phrases == ("유상 증자",)    # 제목에 적힌 그대로
    assert evidence.phrases[0] in title


def test_no_keyword_and_the_fallback_category_means_the_rules_found_nothing():
    evidence = rule_evidence("분기보고서 (2026.09)", rule_label("other", None), CATEGORIES)
    assert evidence == Evidence("규칙에 적어 둔 낱말이 제목에 하나도 없어서 '기타' 범주로 분류했습니다.")


def test_a_recorded_keyword_that_is_not_in_the_title_is_said_plainly_and_no_phrase_is_made_up():
    evidence = rule_evidence("분기보고서 (2026.09)", rule_label("legal", "소송"), CATEGORIES)
    assert evidence.terms == ("소송",)
    assert evidence.phrases == ()
    assert evidence.reason == ("라벨을 붙일 때는 낱말 \"소송\" 때문에 '소송·제재' 범주로 분류했는데, "
                               "지금 제목에는 그 낱말이 없습니다.")


@pytest.mark.parametrize("keyword", [None, ""])
def test_no_keyword_with_another_category_is_not_explained_away(keyword):
    # 낱말 없이 '소송·제재'가 붙어 있으면 "낱말이 없어서"라고 적으면 안 된다. 그것은 기타일 때만 참이다.
    evidence = rule_evidence("소송등의제기", rule_label("legal", keyword), CATEGORIES)
    assert evidence == Evidence("걸린 낱말이 기록되어 있지 않아, 왜 '소송·제재' 범주가 됐는지 알 수 없습니다.")


def test_the_stored_label_is_explained_even_when_the_title_has_another_categorys_word():
    # 제목에 "유상증자"도 있지만 저장된 라벨은 "소송"으로 붙었다. 저장된 것을 설명한다.
    evidence = rule_evidence("소송등의제기(유상증자 관련)", rule_label("legal", "소송"), CATEGORIES)
    assert (evidence.terms, evidence.phrases) == (("소송",), ("소송",))
    assert "'소송·제재'" in evidence.reason and "증자" not in evidence.reason


@pytest.mark.parametrize("labeler", ["llm:qwen3-8b:p1", "human:me", "rules:v2", "xrule:v2"])
def test_a_label_that_the_rules_did_not_make_is_refused(labeler):
    with pytest.raises(ValueError, match="규칙이 붙인 라벨이 아닙니다"):
        rule_evidence("소송등의제기", rule_label("legal", "소송", labeler), CATEGORIES)


def test_a_category_that_is_not_in_the_list_is_an_error():
    with pytest.raises(UnknownCategory):
        rule_evidence("소송등의제기", rule_label("mna", "합병"), CATEGORIES)


@pytest.mark.parametrize("title, category, keyword", [
    ("주요사항보고서(유상증자결정)", "financing", "유상증자"),
    ("[기재정정] 소 송 등의 제기", "legal", "소송"),
    ("분기보고서", "other", None),
    ("분기보고서", "legal", "소송"),
    ("분기보고서", "legal", None),
])
def test_every_phrase_is_in_the_title_and_every_reason_names_the_category(title, category, keyword):
    evidence = rule_evidence(title, rule_label(category, keyword), CATEGORIES)
    assert all(phrase in title for phrase in evidence.phrases)
    assert f"'{CATEGORIES.get(category).name}'" in evidence.reason
