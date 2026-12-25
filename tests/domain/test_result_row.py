from datetime import date

import pytest

from kmec.domain.document import Document
from kmec.domain.evidence import Evidence
from kmec.domain.result_row import COMPANY_NOT_NAMED, Classification, InvalidResultRow, ResultRow
from kmec.domain.tags import Tag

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


# ── 태그와 회사 이름 ──────────────────────────────────────────────────────────

NEWS = Document("news:0123456789abcdef", "news", "000001", "가나전자", "부품주 강세에 지수 상승", date(2026, 1, 3))


def test_a_row_has_no_tags_and_a_named_company_unless_told():
    row = ResultRow(FILING)
    assert (row.tags, row.is_company_named, row.company) == (None, True, "가나전자")


def test_tags_not_tried_yet_differ_from_no_tag_found():
    assert ResultRow(NEWS).tags is None
    assert ResultRow(NEWS, tags=()).tags == ()
    assert ResultRow(NEWS, tags=(Tag("빛", "지붕판"), Tag("바람"))).tags == (Tag("빛", "지붕판"), Tag("바람"))


@pytest.mark.parametrize("tags", [[Tag("빛")], frozenset({Tag("빛")}), ("빛",), (Tag("빛"), None), "빛"])
def test_tags_must_be_a_tuple_of_tags(tags):
    with pytest.raises(InvalidResultRow):
        ResultRow(NEWS, tags=tags)


def test_a_company_not_named_in_the_title_is_not_shown():
    row = ResultRow(NEWS, is_company_named=False)
    assert COMPANY_NOT_NAMED == "(종목 미확인)"
    assert row.company == "(종목 미확인)"
    assert row.document.corp_name == "가나전자"       # 문서는 그대로다. 보여 줄 이름만 가린다


@pytest.mark.parametrize("value", [None, 0, 1, "yes"])
def test_whether_the_company_is_named_must_be_true_or_false(value):
    with pytest.raises(InvalidResultRow):
        ResultRow(NEWS, is_company_named=value)
