from datetime import date

import pytest

from kmec.domain.document import Document
from kmec.domain.evidence import Evidence
from kmec.domain.result_row import Classification, InvalidResultRow, ResultRow

# 아래 값은 모두 시험용으로 지어낸 것이다.
FILING = Document("dart:20260102000001", "dart", "000001", "가나전자", "현금ㆍ현물배당결정", date(2026, 1, 2))
EVIDENCE = Evidence("제목에 있는 낱말 \"배당\" 때문입니다.", terms=("배당",), phrases=("배당",))
CLASSIFICATION = Classification("rule:v1", "shareholder_return", "배당·자사주", EVIDENCE)


def test_a_row_holds_the_document_and_its_classification():
    row = ResultRow(FILING, CLASSIFICATION)
    assert row.document is FILING
    assert (row.classification.labeler, row.classification.category, row.classification.category_name,
            row.classification.evidence) == ("rule:v1", "shareholder_return", "배당·자사주", EVIDENCE)


def test_a_row_may_have_no_classification_yet():
    assert ResultRow(FILING).classification is None


@pytest.mark.parametrize("document", [None, "dart:20260102000001", {"title": "제목"}])
def test_a_row_needs_a_document(document):
    with pytest.raises(InvalidResultRow):
        ResultRow(document)


@pytest.mark.parametrize("classification", ["배당·자사주", EVIDENCE, ("rule:v1", "other")])
def test_the_classification_of_a_row_must_be_a_classification(classification):
    with pytest.raises(InvalidResultRow):
        ResultRow(FILING, classification)


@pytest.mark.parametrize("field", ["labeler", "category", "category_name"])
@pytest.mark.parametrize("value", ["", "   ", None, 3])
def test_a_classification_needs_every_name(field, value):
    values = {"labeler": "rule:v1", "category": "other", "category_name": "기타", "evidence": EVIDENCE}
    values[field] = value
    with pytest.raises(InvalidResultRow):
        Classification(**values)


@pytest.mark.parametrize("evidence", [None, "배당", ("배당",)])
def test_a_classification_needs_evidence(evidence):
    with pytest.raises(InvalidResultRow):
        Classification("rule:v1", "other", "기타", evidence)
