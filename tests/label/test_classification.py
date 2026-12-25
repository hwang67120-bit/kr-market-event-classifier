import json

import pytest

from kmec.domain.categories import PARSE_FAIL, PARSE_FAIL_NAME, Category, CategorySet, UnknownCategory
from kmec.domain.label import Label
from kmec.domain.result_row import Classification
from kmec.label.classification import classification_of
from kmec.label.llm_evidence import llm_evidence
from kmec.label.rule_evidence import rule_evidence

# 아래 값은 모두 시험용으로 지어낸 것이다.
CATEGORIES = CategorySet(version=3, fallback="other", categories=(
    Category("financing", "증자", "유상증자와 사채"),
    Category("legal", "소송", "소송과 제재"),
    Category("other", "기타", "위에 들지 않는 것"),
))
TITLE = "가나다전자, 유상증자 결정"
RULE, LLM = "rule:v2", "llm:fake-model:p2"


def label(labeler: str, category: str, evidence: str | None) -> Label:
    return Label("dart:20260102000001", labeler, category, CATEGORIES.version, evidence)


def explained(category: str, evidence: str, reason: str) -> str:
    return json.dumps({"category": category, "evidence": evidence, "reason": reason}, ensure_ascii=False)


def test_a_rule_label_becomes_a_classification_with_the_rule_evidence():
    by_rule = label(RULE, "financing", "유상증자")
    found = classification_of(TITLE, by_rule, CATEGORIES)
    assert found == Classification(RULE, "financing", "증자", rule_evidence(TITLE, by_rule, CATEGORIES))
    assert found.evidence.terms == ("유상증자",) and found.evidence.phrases == ("유상증자",)


def test_an_llm_label_becomes_a_classification_with_the_llm_evidence():
    by_llm = label(LLM, "financing", explained("financing", "유상증자 결정", "돈을 모으는 일입니다."))
    found = classification_of(TITLE, by_llm, CATEGORIES)
    assert found == Classification(LLM, "financing", "증자", llm_evidence(TITLE, by_llm, CATEGORIES))
    assert found.evidence.phrases == ("유상증자 결정",) and found.evidence.reason == "돈을 모으는 일입니다."


def test_what_the_model_claims_but_the_title_does_not_say_is_left_out():
    by_llm = label(LLM, "legal", explained("legal", "소송 제기", "소송입니다."))
    found = classification_of(TITLE, by_llm, CATEGORIES)
    assert found.evidence.phrases == ()
    assert found.evidence.notes == ('모델이 근거로 든 말 "소송 제기": 제목에 없어서 뺐습니다.',)


def test_an_answer_that_could_not_be_read_gets_its_own_name():
    found = classification_of(TITLE, label(LLM, PARSE_FAIL, "잘 모르겠습니다"), CATEGORIES)
    assert (found.category, found.category_name) == (PARSE_FAIL, PARSE_FAIL_NAME)
    assert found.evidence.reason == "모델의 답을 읽지 못해 범주를 정하지 못했습니다."


def test_the_name_comes_from_the_category_of_the_label_not_from_another_one():
    assert classification_of(TITLE, label(RULE, "legal", None), CATEGORIES).category_name == "소송"
    assert classification_of(TITLE, label(RULE, "other", None), CATEGORIES).category_name == "기타"


@pytest.mark.parametrize("labeler", ["human:me", "model:small", "rules:v1", "llms:x"])
def test_a_label_from_neither_rules_nor_the_llm_is_refused(labeler):
    with pytest.raises(ValueError, match="규칙이나 LLM이 붙인 라벨이 아닙니다"):
        classification_of(TITLE, label(labeler, "financing", None), CATEGORIES)


def test_a_category_that_is_not_in_the_list_is_an_error():
    with pytest.raises(UnknownCategory):
        classification_of(TITLE, label(RULE, "mna", None), CATEGORIES)
