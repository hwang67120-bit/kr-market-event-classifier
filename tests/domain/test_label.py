import pytest

from kmec.domain.label import InvalidLabel, Label


def test_a_label_keeps_its_values():
    label = Label("dart:20260102000001", "rule:v1", "financing", 1, evidence="유상증자")
    assert (label.doc_id, label.labeler, label.category) == ("dart:20260102000001", "rule:v1", "financing")
    assert (label.category_version, label.evidence) == (1, "유상증자")


def test_evidence_is_optional():
    assert Label("dart:20260102000001", "rule:v1", "other", 1).evidence is None


@pytest.mark.parametrize("labeler", ["rule:v1", "llm:qwen2.5-7b:p2", "human", "model:koelectra_small-3"])
def test_labeler_names_carry_their_conditions(labeler):
    assert Label("dart:20260102000001", labeler, "other", 1).labeler == labeler


@pytest.mark.parametrize("labeler", ["", "Rule:v1", "1rule", "rule v1", "규칙:v1", None])
def test_bad_labeler_names_are_rejected(labeler):
    with pytest.raises(InvalidLabel):
        Label("dart:20260102000001", labeler, "other", 1)


@pytest.mark.parametrize("change", [
    {"doc_id": ""},
    {"doc_id": "   "},
    {"category": ""},
    {"category": "기타"},            # 범주 이름이 아니라 키를 적어야 한다
    {"category": "Other"},
    {"category_version": 0},
    {"category_version": True},
    {"category_version": "1"},
    {"evidence": 3},
])
def test_bad_values_are_rejected(change):
    values = {"doc_id": "dart:20260102000001", "labeler": "rule:v1", "category": "other",
              "category_version": 1, "evidence": None, **change}
    with pytest.raises(InvalidLabel):
        Label(**values)


def test_parse_fail_can_stand_in_for_a_category():
    """모델의 답을 읽지 못했을 때 범주 자리에 쓰는 이름도 받는다."""
    assert Label("news:0123456789abcdef", "llm:x:p1", "parse_fail", 1, "모르겠음").category == "parse_fail"
