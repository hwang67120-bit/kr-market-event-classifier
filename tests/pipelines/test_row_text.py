from datetime import date

from kmec.domain.document import Document
from kmec.domain.evidence import Evidence
from kmec.domain.result_row import Classification, ResultRow
from kmec.domain.tags import Tag
from kmec.pipelines.row_text import classification_lines, row_lines

# 아래 값은 모두 시험용으로 지어낸 것이다.
LINK = "https://news.example.invalid/1"
NEWS = Document("news:0123456789abcdef", "news", "000001", "가나다전자", "가나다, HBM 대량 수주", date(2026, 1, 8),
                source_url=LINK)
FILING = Document("dart:20260107000005", "dart", "000005", "마바건설", "현금ㆍ현물배당결정", date(2026, 1, 7))
EVENT = Classification("llm:fake-model-1b:p2", "contract", "수주·공급계약",
                       Evidence("수주했다는 제목입니다.", phrases=("HBM 대량 수주",)))


def test_a_news_row_shows_its_tags_before_the_classification():
    row = ResultRow(NEWS, EVENT, tags=(Tag("반도체", "HBM"), Tag("조선")))
    assert row_lines(row) == [
        "2026-01-08 가나다전자 | 가나다, HBM 대량 수주",
        "  태그: 반도체/HBM, 조선",
        "  분류: 수주·공급계약 (contract), 붙인 쪽 llm:fake-model-1b:p2",
        "  근거 문구: HBM 대량 수주",
        "  이유: 수주했다는 제목입니다.",
        f"  원문 주소: {LINK}",
    ]


def test_a_news_row_says_when_tags_and_classification_are_not_attached_yet():
    assert row_lines(ResultRow(NEWS)) == [
        "2026-01-08 가나다전자 | 가나다, HBM 대량 수주",
        "  태그: 아직 붙지 않음",
        "  분류: 아직 붙지 않음",
        f"  원문 주소: {LINK}",
    ]


def test_tags_tried_but_none_found_is_said_differently_from_not_tried():
    assert row_lines(ResultRow(NEWS, tags=()))[1] == "  태그: 없음 (붙여 봤지만 맞는 태그가 없었음)"
    assert row_lines(ResultRow(NEWS, tags=None))[1] == "  태그: 아직 붙지 않음"


def test_a_company_not_named_in_the_title_is_not_written():
    lines = row_lines(ResultRow(NEWS, is_company_named=False))
    assert lines[0] == "2026-01-08 (종목 미확인) | 가나다, HBM 대량 수주"
    assert not any("가나다전자" in line for line in lines)


def test_a_filing_row_has_no_tag_line_even_when_tags_are_given():
    assert row_lines(ResultRow(FILING)) == ["2026-01-07 마바건설 | 현금ㆍ현물배당결정", "  분류: 아직 붙지 않음",
                                            "  원문 주소: 없음"]
    assert not any(line.startswith("  태그") for line in row_lines(ResultRow(FILING, tags=(Tag("조선"),))))


def test_every_part_of_the_evidence_is_written_in_order():
    evidence = Evidence("이유입니다.", terms=("배당", "현금"), phrases=("현금ㆍ현물배당",), notes=("첫째 말", "둘째 말"))
    row = ResultRow(FILING, Classification("rule:v1", "shareholder_return", "배당·자사주", evidence))
    assert row_lines(row) == [
        "2026-01-07 마바건설 | 현금ㆍ현물배당결정",
        "  분류: 배당·자사주 (shareholder_return), 붙인 쪽 rule:v1",
        "  근거 낱말: 배당, 현금",
        "  근거 문구: 현금ㆍ현물배당",
        "  이유: 이유입니다.",
        "  덧붙이는 말: 첫째 말",
        "  덧붙이는 말: 둘째 말",
        "  원문 주소: 없음",
    ]


def test_evidence_without_words_or_phrases_has_only_the_reason():
    row = ResultRow(FILING, Classification("rule:v1", "other", "기타", Evidence("낱말이 없습니다.")))
    assert row_lines(row)[1:3] == ["  분류: 기타 (other), 붙인 쪽 rule:v1", "  이유: 낱말이 없습니다."]
    assert len(row_lines(row)) == 4


# ── 분류 하나만 글로 ──────────────────────────────────────────────────────────

def test_a_classification_alone_becomes_the_same_lines_as_in_a_row():
    assert classification_lines(EVENT) == [
        "  분류: 수주·공급계약 (contract), 붙인 쪽 llm:fake-model-1b:p2",
        "  근거 문구: HBM 대량 수주",
        "  이유: 수주했다는 제목입니다.",
    ]
    assert classification_lines(EVENT) == row_lines(ResultRow(FILING, EVENT))[1:-1]


def test_no_classification_is_said_in_one_line():
    assert classification_lines(None) == ["  분류: 아직 붙지 않음"]


def test_terms_and_notes_of_a_classification_get_their_own_lines():
    by_rule = Classification("rule:v1", "financing", "증자·감자·사채",
                             Evidence("낱말 때문입니다.", terms=("유상증자", "사채"), notes=("첫째 말", "둘째 말")))
    assert classification_lines(by_rule) == [
        "  분류: 증자·감자·사채 (financing), 붙인 쪽 rule:v1",
        "  근거 낱말: 유상증자, 사채",
        "  이유: 낱말 때문입니다.",
        "  덧붙이는 말: 첫째 말",
        "  덧붙이는 말: 둘째 말",
    ]
